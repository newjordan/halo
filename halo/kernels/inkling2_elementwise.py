"""Fused Triton elementwise kernels for Inkling 2 attention output gating and per-head L2-clipped norms.
Eliminates per-layer fp32 casts, intermediate buffers, and multi-kernel launch chains across all 48 effective layers."""

from __future__ import annotations

import ctypes
import functools
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels import sm90_res_mg_cuda
from halo.kernels.gradient_mode import run_kernel_function

_FLOAT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_GATE_BLOCK = 1024
_L2_EPS = 1e-6
_L2_EPS_CONST = tl.constexpr(1e-6)
# The two-warp Triton forward already reads each state once. Only opt in architectures with a measured win.
_SPLIT_Q1_CUDA_SMS: tuple[tuple[int, int], ...] = ()

# The native residual forward saves one probability and inverse RMS per state. Consume the Q/K/V/(MLP)
# adjoints directly, without stacking FP32 planes, and accumulate the previous reader's rounded BF16 adjoint.
_SPLIT_RESIDUAL_SOURCE = r"""
#include <cuda_bf16.h>
using B = __nv_bfloat16;
constexpr int D = 2304, T = D / 8, W = T / 32;
struct V { float x[8]; };

struct Args {
    const B *blocks;
    const void *partial, *query;
    const B *last;
    float *weights, *inv;
    const float *grad[4];
    const B *carry;
    const void *skip;
    B *db;
    void *dp;
    B *dl;
    int n, row_stride, step, carry_stride, partial_bf, query_bf;
    float *out;
    const float *cached;
    float eps;
};
__device__ __forceinline__ V unpack(uint4 b) {
    V v;
    unsigned pairs[] = {b.x,b.y,b.z,b.w};
    #pragma unroll
    for (int j=0; j<4; ++j) {
        v.x[2*j] = __uint_as_float(pairs[j]<<16);
        v.x[2*j+1] = __uint_as_float(pairs[j]&0xffff0000u);
    }
    return v;
}
__device__ __forceinline__ V read8(const void *src, int i, bool bf) {
    if (bf) return unpack(__ldg(static_cast<const uint4*>(src)+i/8));
    V v;
    auto p = static_cast<const float4*>(src) + i/4;
    #pragma unroll
    for (int j=0; j<8; j+=4) {
        float4 f = __ldg(p+j/4);
        v.x[j]=f.x; v.x[j+1]=f.y; v.x[j+2]=f.z; v.x[j+3]=f.w;
    }
    return v;
}
__device__ __forceinline__ unsigned pair(float lo, float hi) {
    unsigned bits;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(bits) : "f"(hi), "f"(lo));
    return bits;
}
// One uint4 per lane per BF16 state. A float partial occupies two planes, never rounded to BF16.
#ifdef SPLIT_SM86
constexpr int Cached = 8;
#else
constexpr int Cached = 10;
#endif
template<bool Save, bool Full=false> __device__ __forceinline__ V state(Args a, int m, int row, int col, uint4 *cache) {
    if (m == a.n && !a.partial_bf) {
        if (!Full && m>=Cached) return read8(a.partial,row*D+col,false);
        auto p = reinterpret_cast<float4*>(cache+m*T);
        if (Save) {
            auto src = static_cast<const float4*>(a.partial)+(row*D+col)/4;
            p[0]=__ldg(src); p[T]=__ldg(src+1);
        }
        float4 l=p[0], h=p[T];
        return {{l.x,l.y,l.z,l.w,h.x,h.y,h.z,h.w}};
    }
    if (!Save && (Full || m<Cached)) return unpack(cache[m*T]);
    const B *src = m==a.n ? static_cast<const B*>(a.partial)+row*D :
                   a.last && m==a.n-1 ? a.last+row*D : a.blocks+row*a.row_stride+m*a.step;
    uint4 b=__ldg(reinterpret_cast<const uint4*>(src+col));
    if (Save && (Full || m<Cached)) cache[m*T]=b;
    return unpack(b);
}
// Same eight-element FMA chain, XOR warp reduction and nine-warp tree as residual_forward.
__device__ __forceinline__ float dot(V a, V b) {
    float s=0;
    #pragma unroll
    for (int j=0; j<8; ++j) s=fmaf(a.x[j],b.x[j],s);
    #pragma unroll
    for (int j=16; j; j/=2) s+=__shfl_xor_sync(~0u,s,j);
    return s;
}
template<int Q> __global__ __launch_bounds__(T, Q==1 ? 4 : 2) void split(Args a) {
    const int row=blockIdx.x, t=threadIdx.x, lane=t%32, col=t*8, count=a.n+1, base=row*count;
    __shared__ float sums[16][2*Q][W], coeff[16][2*Q+1];
    extern __shared__ uint4 cache[];
    V dy[Q];
    #pragma unroll
    for (int q=0; q<Q; ++q) {
        dy[q]=read8(a.grad[q],row*D+col,false);
    }
    for (int m=0; m<count; ++m) {
        V x=state<true>(a,m,row,col,cache+t);
        #pragma unroll
        for (int q=0; q<Q; ++q) {
            float g=dot(x,dy[q]), k=dot(x,read8(a.query,q*D+col,a.query_bf));
            if (!lane) { sums[m][2*q][t/32]=g; sums[m][2*q+1][t/32]=k; }
        }
    }
    __syncthreads();
    if (t<count*2*Q) {
        int m=t/(2*Q), j=t%(2*Q);
        float *p=sums[m][j];
        coeff[m][j]=(((p[0]+p[1])+(p[2]+p[3]))+((p[4]+p[5])+(p[6]+p[7])))+p[8];
    }
    __syncthreads();
    if (t<32) {
        float r=t<count ? __ldg(a.inv+base+t) : 0.f, alpha=0.f;
        #pragma unroll
        for (int q=0; q<Q; ++q) {
            float w=t<count ? __ldg(a.weights+(base+t)*Q+q) : 0.f;
            float dw=t<count ? r*coeff[t][2*q] : 0.f;
            float s=__fmul_rn(w,dw);
            #pragma unroll
            for (int j=8; j; j/=2) s+=__shfl_xor_sync(~0u,s,j);
            if (t<count) {
                float da=w*(dw-s), scale=(1.f/48.f)*r;
                alpha=fmaf(da,scale*coeff[t][2*q+1],fmaf(w,dw,alpha));
                coeff[t][2*q]=r*w;
                coeff[t][2*q+1]=scale*da;
            }
        }
        float norm;
        asm("div.full.f32 %0, %1, %2;" : "=f"(norm) : "f"(r*r), "f"(float(D)));
        if (t<count) coeff[t][2*Q]=norm*alpha;
    }
    __syncthreads();
    int n=a.n-int(a.last!=nullptr);
    for (int m=a.db ? 0 : (a.dl ? n : a.n); m<count-int(!a.dp); ++m) {
        V x=state<false>(a,m,row,col,cache+t), dx={};
        #pragma unroll
        for (int q=0; q<Q; ++q) {
            float g=coeff[m][2*q], k=coeff[m][2*q+1];
            V query=read8(a.query,q*D+col,a.query_bf);
            #pragma unroll
            for (int j=0; j<8; ++j) dx.x[j]=fmaf(k,query.x[j],fmaf(g,dy[q].x[j],dx.x[j]));
        }
        bool partial=m==a.n, bf=!partial || a.partial_bf;
        int offset=row*D+col;
        bool add = (m<n && a.carry) || (partial && a.skip);
        V extra={};
        if (m<n && a.carry) extra=read8(a.carry,row*a.carry_stride+m*D+col,true);
        if (partial && a.skip) extra=read8(a.skip,offset,bf);
        #pragma unroll
        for (int j=0; j<8; ++j) {
            float v=fmaf(-coeff[m][2*Q],x.x[j],dx.x[j]);
            dx.x[j]=add ? __fadd_rn(bf ? float(B(v)) : v,extra.x[j]) : v;
        }
        // Stream the write-only gradients; keep the two-pass input history cacheable.
        const float *v=dx.x;
        if (bf) {
            B *dst=partial ? static_cast<B*>(a.dp)+offset : (m<n ? a.db+(row*n+m)*D+col : a.dl+offset);
            __stcs(reinterpret_cast<uint4*>(dst),
                   make_uint4(pair(v[0],v[1]),pair(v[2],v[3]),pair(v[4],v[5]),pair(v[6],v[7])));
        } else {
            float4 *dst=static_cast<float4*>(a.dp)+offset/4;
            __stcs(dst,make_float4(v[0],v[1],v[2],v[3]));
            __stcs(dst+1,make_float4(v[4],v[5],v[6],v[7]));
        }
    }
}
__device__ __forceinline__ float divide(float a,float b) {
    float v;
    asm("div.full.f32 %0, %1, %2;" : "=f"(v) : "f"(a), "f"(b));
    return v;
}
__device__ __forceinline__ float exponential(float x) {
    float v;
    asm("ex2.approx.f32 %0, %1;" : "=f"(v) : "f"(x*1.4426950408889634f));
    return v;
}
// Reproduce the two-warp split-vector reduction: four 512-column stripes, then a separate 256 tail.
template<int N> __device__ __forceinline__ float reduce_dot(const float *x,const float *y) {
    float s=x[1]*y[1];
    s=fmaf(x[0],y[0],s);
    #pragma unroll
    for (int j=2; j<N; ++j) s=fmaf(x[j],y[j],s);
    #pragma unroll
    for (int j=16; j; j/=2) s+=__shfl_xor_sync(~0u,s,j);
    return s;
}
__global__ __launch_bounds__(T) void split_fwd_q1(Args a) {
    const int row=blockIdx.x, t=threadIdx.x, count=a.n+1, base=row*count;
    extern __shared__ uint4 cache[];
    __shared__ float4 sums[10][2];
    __shared__ float2 blend[10];
    __shared__ float norm;
    // Coalesce each row once, then let four independent pairs of warps reduce the cached states.
    #pragma unroll 4
    for (int m=0; m<a.n; ++m) state<true,true>(a,m,row,t*8,cache+t);
    state<true,true>(a,a.n,row,t*8,cache+t);
    __syncthreads();
    if (t<256 && t/64<count) {
        const int lane=t%64;
        float query[36];
        #pragma unroll
        for (int i=0; i<5; ++i) {
            int col=i<4 ? i*512+lane*8 : 2048+(lane/2)*8;
            V v=read8(a.query,col,true);
            #pragma unroll
            for (int j=0; j<(i<4 ? 8 : 4); ++j) query[i*8+j]=i==4 && lane%2 ? v.x[j+4] : v.x[j];
        }
        for (int m=t/64; m<count; m+=4) {
            float x[36];
            #pragma unroll
            for (int i=0; i<5; ++i) {
                int col=i<4 ? i*512+lane*8 : 2048+(lane/2)*8;
                V v=state<false,true>(a,m,row,col,cache+col/8);
                #pragma unroll
                for (int j=0; j<(i<4 ? 8 : 4); ++j) x[i*8+j]=i==4 && lane%2 ? v.x[j+4] : v.x[j];
            }
            float d=reduce_dot<32>(x,query);
            float h=reduce_dot<4>(x+32,query+32);
            float s=0.f, r=0.f;
            if (!a.cached || m==a.n) {
                s=reduce_dot<32>(x,x);
                r=reduce_dot<4>(x+32,x+32);
            }
            if (!(t%32)) sums[m][lane/32]=make_float4(d,h,s,r);
        }
    }
    __syncthreads();
    if (t<32) {
        float dot=0.f, scale=0.f, inv=0.f;
        if (t<count) {
            float4 l=sums[t][0], h=sums[t][1];
            dot=(l.x+h.x)+(l.y+h.y);
            if (a.cached && t<a.n) inv=__ldg(a.cached+base+t);
            else {
                float ms=divide((l.z+h.z)+(l.w+h.w),D)+a.eps;
                asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(ms));
            }
            a.inv[base+t]=inv;
            scale=inv*(1.f/48.f);
        }
        // Parallel prefix maxima; retain the online rescaling and FMA order of the FP32 output.
        float score=__fmul_rn(dot,scale), peak=score;
        #pragma unroll
        for (int j=1; j<10; j*=2) {
            float prev=__shfl_up_sync(~0u,peak,j);
            if (t>=j) peak=fmaxf(peak,prev);
        }
        float prev=__shfl_up_sync(~0u,peak,1);
        float alpha=t ? exponential(prev-peak) : 0.f, p=exponential(fmaf(dot,scale,-peak));
        if (t<count) blend[t]=make_float2(alpha,p*inv);
        float total=0.f;
        for (int m=0; m<count; ++m)
            total=fmaf(total,__shfl_sync(~0u,alpha,m),__shfl_sync(~0u,p,m));
        float mx=__shfl_sync(~0u,peak,count-1);
        if (t<count) a.weights[base+t]=divide(exponential(score-mx),total);
        if (!t) norm=divide(1.f,total);
    }
    __syncthreads();
    V acc={};
    for (int m=0; m<count; ++m) {
        V x=state<false,true>(a,m,row,t*8,cache+t);
        float2 b=blend[m];
        #pragma unroll
        for (int j=0; j<8; ++j) {
            bool tail=t>=256 || (t>=192 && j==7);
            acc.x[j]=tail ? fmaf(acc.x[j],b.x,__fmul_rn(b.y,x.x[j])) : fmaf(b.y,x.x[j],__fmul_rn(acc.x[j],b.x));
        }
    }
    // The residual feeds an FP32 gate/norm. Rounding here would also change its backward.
    #pragma unroll
    for (int j=0; j<8; j+=4) {
        float *v=acc.x+j;
        __stcs(reinterpret_cast<float4*>(a.out+row*D+t*8+j),make_float4(v[0]*norm,v[1]*norm,v[2]*norm,v[3]*norm));
    }
}
#ifndef __CUDACC_RTC__
extern "C" int warm() {
    for (auto fn : {split<1>, split<3>, split<4>, split_fwd_q1}) {
        cudaError_t err=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,65536);
        if (err!=cudaSuccess) return err;
    }
    return cudaSuccess;
}
extern "C" int launch(Args *a, int rows, int q, cudaStream_t stream) {
    const int count=a->n+1, planes=q==0 || count<=Cached ? count+!a->partial_bf : Cached;
    const int bytes=planes*T*sizeof(uint4);
    if (q==0) split_fwd_q1<<<rows,T,bytes,stream>>>(*a);
    else if (q==1) split<1><<<rows,T,bytes,stream>>>(*a);
    else if (q==3) split<3><<<rows,T,bytes,stream>>>(*a);
    else split<4><<<rows,T,bytes,stream>>>(*a);
    return cudaGetLastError();
}
#endif
"""


@functools.cache
def _split_residual_kernel(sm, device_index):
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Warm the split residual kernels before capturing the backbone")
    nvcc = shutil.which("nvcc") or os.path.join(os.environ.get("CUDA_HOME", "/usr/local/cuda"), "bin", "nvcc")
    with tempfile.TemporaryDirectory() as directory:
        source = Path(directory) / "split.cu"
        binary = source.with_suffix(".so")
        source.write_text(("#define SPLIT_SM86\n" if sm == 86 else "") + _SPLIT_RESIDUAL_SOURCE)
        subprocess.run(
            [nvcc, "-shared", "-Xcompiler", "-fPIC", "-O3", "-std=c++17", f"-arch=sm_{sm}", source, "-o", binary],
            check=True,
        )
        library = ctypes.CDLL(str(binary))
        torch.cuda.check_error(library.warm())
        launch = library.launch
    launch.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    launch.restype = ctypes.c_int
    return launch


class _ResidualArgs(ctypes.Structure):
    _fields_ = [
        ("ptrs", ctypes.c_void_p * 15), ("sizes", ctypes.c_int * 6), ("out", ctypes.c_void_p),
        ("cached", ctypes.c_void_p), ("eps", ctypes.c_float),
    ]


def warm_split_residual(device):
    """Load split kernels and opt in to dynamic shared memory before graph capture."""
    if sm90_res_mg_cuda.load_kernels(device) is None:
        return None
    major, minor = torch.cuda.get_device_capability(device)
    with torch.cuda.device(device):
        return _split_residual_kernel(10 * major + minor, torch.cuda.current_device())


class _SplitResidual(torch.autograd.Function):
    @staticmethod
    def forward(ctx, blocks, partial, query, last, eps, cached, inv, launch):
        flat = blocks.flatten(0, -3)
        rows, _, width = flat.shape
        q = query.shape[0]
        out = partial.new_empty((*partial.shape[:-1], q, width), dtype=torch.float32)
        weights = out.new_empty((rows, inv.shape[1], q))
        if (
            q == 1 and launch is not None and query.dtype == torch.bfloat16 and inv.shape[1] <= 10
            and _SPLIT_Q1_CUDA_SMS and torch.cuda.get_device_capability(partial.device) in _SPLIT_Q1_CUDA_SMS
        ):
            args = _ResidualArgs()
            args.ptrs[:6] = [t.data_ptr() if t is not None else None for t in (flat, partial, query, last, weights, inv)]
            args.sizes[:] = inv.shape[1] - 1, flat.stride(0), flat.stride(1), 0, partial.dtype == torch.bfloat16, 1
            args.out, args.cached, args.eps = out.data_ptr(), cached.data_ptr() if cached is not None else None, eps
            with torch.cuda.device(partial.device):
                torch.cuda.check_error(launch(ctypes.byref(args), rows, 0, torch.cuda.current_stream().cuda_stream))
        elif q == 1:
            from halo.kernels.block_residual import (  # noqa: PLC0415
                _SPLIT_LO_H,
                _block_residual_fwd_q1_split_kernel,
                _m_pad,
                _split_hi_h,
            )

            high = _split_hi_h(width)
            _block_residual_fwd_q1_split_kernel[(rows,)](
                flat,
                partial.reshape(rows, width),
                query,
                out,
                weights,
                inv,
                rows,
                inv.shape[1] - 1,
                width,
                flat.stride(0),
                flat.stride(1),
                eps,
                width**-0.5,
                last,
                cached,
                M_PAD=_m_pad(inv.shape[1]),
                BLOCK_LO=_SPLIT_LO_H,
                BLOCK_HI=high,
                FULL_HI=width == _SPLIT_LO_H + high,
                num_warps=2,
            )
        elif not sm90_res_mg_cuda.try_residual(flat, partial, query, last, out, weights, inv, eps, cached):
            raise RuntimeError("Unsupported input to the native Inkling split residual")
        ctx.save_for_backward(flat, partial, query, last, weights, inv)
        ctx.launch = launch
        ctx.set_materialize_grads(False)
        return (*out.unbind(-2), blocks, partial)

    @staticmethod
    @once_differentiable
    def backward(ctx, *grads):
        *dy, carry, skip = grads
        blocks, partial, query, last, weights, inv = ctx.saved_tensors
        if all(g is None for g in dy):
            return carry, skip, None, None, None, None, None, None
        rows, n, width = blocks.shape
        dy = [g.contiguous() if g is not None else partial.new_zeros(partial.shape, dtype=torch.float32) for g in dy]
        dy = [g.clone() if g.data_ptr() % 16 else g for g in dy]
        if carry is not None:
            carry = carry.flatten(0, -3)
            if carry.data_ptr() % 16 or carry.stride(0) % 8 or carry.stride(-1) != 1 or (n > 1 and carry.stride(1) != width):
                carry = carry.clone(memory_format=torch.contiguous_format)
        if skip is not None:
            skip = skip.contiguous() if not skip.data_ptr() % 16 else skip.clone(memory_format=torch.contiguous_format)
        db = blocks.new_empty((*partial.shape[:-1], n, width)) if ctx.needs_input_grad[0] else None
        dp = torch.empty_like(partial) if ctx.needs_input_grad[1] else None
        dl = torch.empty_like(last) if ctx.needs_input_grad[3] else None
        args = _ResidualArgs()
        tensors = (blocks, partial, query, last, weights, inv, *dy, *([None] * (4 - len(dy))), carry, skip, db, dp, dl)
        args.ptrs[:] = [t.data_ptr() if t is not None else None for t in tensors]
        args.sizes[:] = (
            inv.shape[1] - 1, blocks.stride(0), blocks.stride(1), carry.stride(0) if carry is not None else 0,
            partial.dtype == torch.bfloat16, query.dtype == torch.bfloat16,
        )
        with torch.cuda.device(partial.device):
            torch.cuda.check_error(ctx.launch(ctypes.byref(args), rows, len(dy), torch.cuda.current_stream().cuda_stream))
        return db, dp, None, dl, None, None, None, None


def split_residual(blocks, partial, query, eps, last=None, rms=None):
    """Return separate query outputs and identity edges for ordered accumulation of both residual gradients."""
    n = blocks.shape[-2] + int(last is not None)
    if (
        partial.shape[-1] != 2304 or not partial.is_cuda or not partial.is_contiguous() or not partial.numel()
        or partial.dtype not in (torch.bfloat16, torch.float32) or blocks.dtype != torch.bfloat16
        or partial.ndim != 3 or blocks.shape != (*partial.shape[:-1], blocks.shape[-2], 2304)
        or blocks.stride(-1) != 1 or any(s % 8 for s in blocks.stride()[:-1])
        or any(t is not None and (t.device != partial.device or t.data_ptr() % 16) for t in (partial, blocks, query, last))
        or partial.numel() > (2**31 - 1) // (n + 1)
        or query.requires_grad or query.dtype not in (torch.bfloat16, torch.float32)
        or query.shape not in ((1, 2304), (3, 2304), (4, 2304)) or n >= 16
        or (last is not None and (last.shape != partial.shape or not last.is_contiguous() or last.dtype != blocks.dtype))
        or (last is not None and blocks.requires_grad and not last.requires_grad)
    ):
        return None
    launch = warm_split_residual(partial.device)
    if launch is None:
        return None
    eps = torch.finfo(torch.float32).eps if eps is None else eps
    inv = partial.new_empty((partial.numel() // 2304, n + 1), dtype=torch.float32)
    cached = rms.lookup(blocks, eps, inv) if rms is not None and last is None and len(query) == 1 else None
    *outputs, carry, skip = _SplitResidual.apply(blocks, partial, query.contiguous(), last, eps, cached, inv, launch)
    return tuple(outputs), carry, skip


@triton.jit(do_not_specialize=["n"])
def _sum_three_kernel(a, b, c, out, n, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = i < n
    x = tl.load(a + i, mask, 0.0).to(tl.float32)
    y = tl.load(b + i, mask, 0.0).to(tl.float32)
    z = tl.load(c + i, mask, 0.0).to(tl.float32)
    # Match eager accumulation, including the BF16 rounding after the first pair.
    pair = (x + y).to(tl.bfloat16).to(tl.float32)
    tl.store(out + i, pair + z, mask)


class _ThreeWayInput(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.set_materialize_grads(False)
        return x, x, x

    @staticmethod
    @once_differentiable
    def backward(ctx, first, second, last):
        grads = tuple(g for g in (last, second, first) if g is not None)
        if not grads:
            return None
        if len(grads) < 3 or not all(g.is_contiguous() for g in grads):
            return sum(grads[1:], grads[0])
        out = torch.empty_like(first)
        _sum_three_kernel[(triton.cdiv(out.numel(), _GATE_BLOCK),)](*grads, out, out.numel(), BLOCK=_GATE_BLOCK)
        return out


def three_way_input(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Share one BF16 input across three branches, combining their gradients in reverse consumer order."""
    if torch.is_grad_enabled() and x.requires_grad and x.is_cuda and x.dtype == torch.bfloat16 and x.numel():
        return _ThreeWayInput.apply(x)
    return x, x, x


@triton.jit(do_not_specialize=["n"])
def _sigmoid_gate_mul_fwd_kernel(a_ptr, g_ptr, out_ptr, n, BLOCK: tl.constexpr):
    idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < n
    a = tl.load(a_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    if isinstance(g_ptr, tl.tuple):
        src, stride, cols, saved_g = g_ptr
        g = tl.load(src + idx + (idx // cols) * (stride - cols), mask=mask, other=0.0).to(tl.float32)
        if saved_g is not None:
            tl.store(saved_g + idx, g, mask=mask)
    else:
        g = tl.load(g_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + idx, a * tl.sigmoid(g), mask=mask)


@triton.jit(do_not_specialize=["n"])
def _sigmoid_gate_mul_bwd_kernel(
    a_ptr,
    g_ptr,
    dout_ptr,
    da_ptr,
    dg_ptr,
    n,
    NEED_DA: tl.constexpr,
    NEED_DG: tl.constexpr,
    BLOCK: tl.constexpr,
):
    idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < n
    a = tl.load(a_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    dout = tl.load(dout_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    s = tl.sigmoid(g)
    if NEED_DA:
        tl.store(da_ptr + idx, dout * s, mask=mask)
    if NEED_DG:
        tl.store(dg_ptr + idx, dout * a * s * (1.0 - s), mask=mask)


@triton.jit(do_not_specialize=["n"])
def _sigmoid_gate_mul_bwd_recompute_kernel(
    a_ptr,
    g_ptr,
    dout_ptr,
    da_ptr,
    dg_ptr,
    gated_ptr,
    n,
    NEED_DA: tl.constexpr,
    NEED_DG: tl.constexpr,
    NEED_GATED: tl.constexpr,
    BLOCK: tl.constexpr,
    FULL: tl.constexpr,
):
    idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = tl.full((BLOCK,), True, tl.int1) if FULL else idx < n
    a = tl.load(a_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    s = tl.sigmoid(g)
    if NEED_GATED:
        tl.store(gated_ptr + idx, a * s, mask=mask)
    if NEED_DA or NEED_DG:
        dout = tl.load(dout_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        if NEED_DA:
            tl.store(da_ptr + idx, dout * s, mask=mask)
        if NEED_DG:
            tl.store(dg_ptr + idx, dout * a * s * (1.0 - s), mask=mask)


@triton.jit
def _sigmoid_gate_mul_fp8_split_fwd_kernel(
    a_ptr,
    g_ptr,
    out_bf16_ptr,
    out_fp8_ptr,
    scale_ptr,
    saved_g,
    stride,
    cols: tl.constexpr,
    BLOCK_LO: tl.constexpr,
    BLOCK_HI: tl.constexpr,
):
    """Single-pass ``gated = a * sigmoid(g)`` emitting both BF16 (for LoRA-A) and rowwise FP8 + scale (for ``_scaled_mm``)."""
    r = tl.program_id(0).to(tl.int64)
    c0 = tl.arange(0, BLOCK_LO)
    c1 = BLOCK_LO + tl.arange(0, BLOCK_HI)
    in1 = c1 < cols
    base = r * cols
    a0 = tl.load(a_ptr + base + c0).to(tl.float32)
    g0 = tl.load(g_ptr + r * stride + c0).to(tl.float32)
    a1 = tl.load(a_ptr + base + c1, mask=in1, other=0.0).to(tl.float32)
    g1 = tl.load(g_ptr + r * stride + c1, mask=in1, other=0.0).to(tl.float32)
    if saved_g is not None:
        tl.store(saved_g + base + c0, g0)
        tl.store(saved_g + base + c1, g1, mask=in1)
    y0 = a0 * tl.sigmoid(g0)
    y1 = a1 * tl.sigmoid(g1)
    tl.store(out_bf16_ptr + base + c0, y0.to(out_bf16_ptr.dtype.element_ty))
    tl.store(out_bf16_ptr + base + c1, y1.to(out_bf16_ptr.dtype.element_ty), mask=in1)
    amax = tl.maximum(tl.maximum(tl.max(tl.abs(y0), axis=0), tl.max(tl.abs(y1), axis=0)), 1e-12)
    scale = amax / 448.0
    inv = 448.0 / amax
    tl.store(out_fp8_ptr + base + c0, tl.clamp(y0 * inv, -448.0, 448.0).to(out_fp8_ptr.dtype.element_ty))
    tl.store(out_fp8_ptr + base + c1, tl.clamp(y1 * inv, -448.0, 448.0).to(out_fp8_ptr.dtype.element_ty), mask=in1)
    tl.store(scale_ptr + r, scale)


@triton.jit(do_not_specialize=["n_rows"])
def _sigmoid_gate_mul_fp8_fwd_kernel(
    a_ptr,
    g_ptr,
    out_bf16_ptr,
    out_fp8_ptr,
    scale_ptr,
    saved_g,
    stride,
    n_rows,
    cols,
    BLOCK_C: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    if r >= n_rows:
        return
    c = tl.arange(0, BLOCK_C)
    in_c = c < cols
    base = r * cols
    a = tl.load(a_ptr + base + c, mask=in_c, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + r * stride + c, mask=in_c, other=0.0).to(tl.float32)
    if saved_g is not None:
        tl.store(saved_g + base + c, g, mask=in_c)
    y = tl.where(in_c, a * tl.sigmoid(g), 0.0)
    tl.store(out_bf16_ptr + base + c, y.to(out_bf16_ptr.dtype.element_ty), mask=in_c)
    amax = tl.maximum(tl.max(tl.abs(y), axis=0), 1e-12)
    scale = amax / 448.0
    inv = 448.0 / amax
    tl.store(out_fp8_ptr + base + c, tl.clamp(y * inv, -448.0, 448.0).to(out_fp8_ptr.dtype.element_ty), mask=in_c)
    tl.store(scale_ptr + r, scale)


def projection_save_buffer(plane: torch.Tensor) -> torch.Tensor | None:
    """Materialize only the consumed plane, never retain the packed projection for backward."""
    if not plane.is_contiguous() or plane.untyped_storage().nbytes() > plane.nbytes:
        return torch.empty_like(plane, memory_format=torch.contiguous_format)
    return None


def _gate_rows(g: torch.Tensor) -> torch.Tensor:
    return (g if g.stride(-1) == 1 else g.contiguous()).reshape(-1, g.shape[-1])


def sigmoid_gate_mul_fwd_with_fp8_raw(
    a_c: torch.Tensor, g_c: torch.Tensor, saved_g: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-pass ``a * sigmoid(g)`` emitting ``(gated_2d_bf16, gated_2d_fp8, row_scale_m1)`` (0 extra read of gated)."""
    cols = a_c.shape[-1]
    n_rows = a_c.numel() // cols
    out_bf16 = torch.empty((n_rows, cols), device=a_c.device, dtype=a_c.dtype)
    out_fp8 = torch.empty((n_rows, cols), device=a_c.device, dtype=torch.float8_e4m3fn)
    scale = torch.empty((n_rows, 1), device=a_c.device, dtype=torch.float32)
    if n_rows == 0:
        return out_bf16, out_fp8, scale
    rows = _gate_rows(g_c)
    if 2048 < cols <= 4096:
        blk_hi = max(64, triton.next_power_of_2(cols - 2048))
        _sigmoid_gate_mul_fp8_split_fwd_kernel[(n_rows,)](
            a_c, rows, out_bf16, out_fp8, scale, saved_g, rows.stride(0), cols,
            BLOCK_LO=2048, BLOCK_HI=blk_hi, num_warps=4
        )
    elif cols <= 2048:
        blk_c = max(64, triton.next_power_of_2(cols))
        _sigmoid_gate_mul_fp8_fwd_kernel[(n_rows,)](
            a_c, rows, out_bf16, out_fp8, scale, saved_g, rows.stride(0), n_rows, cols,
            BLOCK_C=blk_c, num_warps=4 if blk_c >= 1024 else 2
        )
    else:
        y = sigmoid_gate_mul_fwd_raw(a_c, rows, saved_g).reshape(n_rows, cols)
        out_bf16.copy_(y)
        amax = y.float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
        scale.copy_(amax / 448.0)
        out_fp8.copy_((y.float() * (448.0 / amax)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn))
    return out_bf16, out_fp8, scale


def sigmoid_gate_mul_fwd_raw(a_c: torch.Tensor, g_c: torch.Tensor, saved_g: torch.Tensor | None = None) -> torch.Tensor:
    """Raw CUDA forward ``(a * sigmoid(g)).to(a.dtype)`` without autograd tape (for fused gated-output LoRA)."""
    out = torch.empty_like(a_c)
    n = a_c.numel()
    if n > 0:
        rows = _gate_rows(g_c)
        gate = rows if rows.is_contiguous() and saved_g is None else (rows, rows.stride(0), rows.shape[1], saved_g)
        _sigmoid_gate_mul_fwd_kernel[(triton.cdiv(n, _GATE_BLOCK),)](a_c, gate, out, n, BLOCK=_GATE_BLOCK)
    return out


def sigmoid_gate_mul_bwd_with_recompute_raw(
    a_c: torch.Tensor,
    g_c: torch.Tensor,
    dout_c: torch.Tensor | None,
    *,
    need_da: bool,
    need_dg: bool,
    need_gated: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Single-pass CUDA backward + transient ``gated`` rematerialization for fused gated-output LoRA."""
    da = torch.empty_like(a_c) if need_da else None
    dg = torch.empty_like(g_c) if need_dg else None
    gated = torch.empty_like(a_c) if need_gated else None
    n = a_c.numel()
    if n > 0 and (need_da or need_dg or need_gated):
        _sigmoid_gate_mul_bwd_recompute_kernel[(triton.cdiv(n, _GATE_BLOCK),)](
            a_c,
            g_c,
            dout_c if (need_da or need_dg) and dout_c is not None else a_c,
            da if need_da and da is not None else a_c,
            dg if need_dg and dg is not None else g_c,
            gated if need_gated and gated is not None else a_c,
            n,
            NEED_DA=need_da,
            NEED_DG=need_dg,
            NEED_GATED=need_gated,
            FULL=n % _GATE_BLOCK == 0,
            BLOCK=_GATE_BLOCK,
        )
    return da, dg, gated


def sigmoid_gate_mul_eager(attn_output: torch.Tensor, gate_logits: torch.Tensor) -> torch.Tensor:
    return (attn_output.float() * torch.sigmoid(gate_logits.float())).to(attn_output.dtype)


class _FusedSigmoidGateMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attn_output: torch.Tensor, gate_logits: torch.Tensor) -> torch.Tensor:
        a_c = attn_output.contiguous()
        saved = projection_save_buffer(gate_logits) if ctx is not None else None
        out = sigmoid_gate_mul_fwd_raw(a_c, gate_logits, saved)
        if ctx is not None:
            ctx.save_for_backward(a_c, saved if saved is not None else gate_logits)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        a_c, g_c = ctx.saved_tensors
        dout_c = grad_out.contiguous()
        need_da, need_dg = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        da = torch.empty_like(a_c) if need_da else None
        dg = torch.empty_like(g_c) if need_dg else None
        n = a_c.numel()
        if n > 0 and (need_da or need_dg):
            _sigmoid_gate_mul_bwd_kernel[(triton.cdiv(n, _GATE_BLOCK),)](
                a_c,
                g_c,
                dout_c,
                da if need_da else a_c,
                dg if need_dg else g_c,
                n,
                NEED_DA=need_da,
                NEED_DG=need_dg,
                BLOCK=_GATE_BLOCK,
            )
        return da, dg


def supports_fused_sigmoid_gate_mul(attn_output: torch.Tensor, gate_logits: torch.Tensor) -> bool:
    return (
        attn_output.is_cuda
        and gate_logits.is_cuda
        and attn_output.shape == gate_logits.shape
        and attn_output.dtype in _FLOAT_DTYPES
        and gate_logits.dtype in _FLOAT_DTYPES
    )


def fused_sigmoid_gate_mul(attn_output: torch.Tensor, gate_logits: torch.Tensor) -> torch.Tensor:
    """Fused ``(attn_output.float() * sigmoid(gate_logits.float())).to(attn_output.dtype)`` on CUDA."""
    if not supports_fused_sigmoid_gate_mul(attn_output, gate_logits) or torch.compiler.is_compiling():
        return sigmoid_gate_mul_eager(attn_output, gate_logits)
    return run_kernel_function(_FusedSigmoidGateMul, attn_output, gate_logits)


_L2_ROWS_PER_CTA = 16


@triton.jit(do_not_specialize=["n_rows", "pos_stride_b", "seq_len"])
def _scaled_l2_clip_fwd_kernel(
    x_ptr,
    scale_ptr,
    pos_ptr,
    out_ptr,
    norm_ptr,
    n_rows,
    seq_len,
    pos_stride_b,
    threshold,
    log_alpha,
    log_n_floor,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    HAS_LOG_SCALE: tl.constexpr,
    SAVE_NORM: tl.constexpr,
):
    # Adjacent CTAs consume adjacent heads of the same tokens, including 16-wide relative heads.
    pid = tl.program_id(0)
    head = (pid % H).to(tl.int64)
    rows = (pid // H).to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
    cols = tl.arange(0, BLOCK_D)
    row_mask = rows < n_rows
    col_mask = cols < D
    mask = row_mask[:, None] & col_mask[None, :]
    offsets = (rows[:, None] * H + head) * D + cols[None, :]
    if isinstance(x_ptr, tl.tuple):
        plane, row_stride, saved_x = x_ptr
        src = rows[:, None] * row_stride + head * D + cols[None, :]
        x = tl.load(plane + src, mask=mask, other=0.0).to(tl.float32)
        if saved_x is not None:
            tl.store(saved_x + offsets, x, mask=mask)
    else:
        x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    if HAS_SCALE:
        s = tl.load(scale_ptr + head * D + cols, mask=col_mask, other=0.0).to(tl.float32)
        y = x * s[None, :]
    else:
        y = x
    norm = tl.sqrt(tl.sum(y * y, axis=1))
    if SAVE_NORM:
        tl.store(norm_ptr + rows * H + head, norm, mask=row_mask)
    clip = tl.minimum(threshold / (norm + _L2_EPS_CONST), 1.0)
    out = y * clip[:, None]
    if HAS_LOG_SCALE:
        b = rows // seq_len
        t = rows % seq_len
        pos = tl.load(pos_ptr + b * pos_stride_b + t, mask=row_mask, other=0).to(tl.float32)
        ratio = tl.maximum((pos + 1.0) / log_n_floor, 1.0)
        tau = 1.0 + log_alpha * tl.log(ratio)
        # Preserve intermediate output dtype rounding between l2_clip and log_scale for parity.
        out = out.to(out_ptr.dtype.element_ty).to(tl.float32) * tau[:, None]
    tl.store(out_ptr + offsets, out, mask=mask)


@triton.jit(do_not_specialize=["n_rows", "pos_stride_b", "seq_len"])
def _scaled_l2_clip_bwd_kernel(
    x_ptr,
    scale_ptr,
    pos_ptr,
    norm_ptr,
    dout_ptr,
    dx_ptr,
    dscale_partial_ptr,
    n_rows,
    seq_len,
    pos_stride_b,
    threshold,
    log_alpha,
    log_n_floor,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    HAS_LOG_SCALE: tl.constexpr,
    NEED_DX: tl.constexpr,
    NEED_DSCALE: tl.constexpr,
):
    pid = tl.program_id(0)
    head = (pid % H).to(tl.int64)
    r_block = (pid // H).to(tl.int64)
    rows = r_block * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
    cols = tl.arange(0, BLOCK_D)
    row_mask = rows < n_rows
    col_mask = cols < D
    mask = row_mask[:, None] & col_mask[None, :]
    offsets = (rows[:, None] * H + head) * D + cols[None, :]
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    dout = tl.load(dout_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    if HAS_LOG_SCALE:
        b = rows // seq_len
        t = rows % seq_len
        pos = tl.load(pos_ptr + b * pos_stride_b + t, mask=row_mask, other=0).to(tl.float32)
        ratio = tl.maximum((pos + 1.0) / log_n_floor, 1.0)
        tau = 1.0 + log_alpha * tl.log(ratio)
        dout = dout * tau[:, None]
    if HAS_SCALE:
        s = tl.load(scale_ptr + head * D + cols, mask=col_mask, other=0.0).to(tl.float32)
        y = x * s[None, :]
    else:
        y = x
    norm = tl.load(norm_ptr + rows * H + head, mask=row_mask, other=0.0)
    denom = norm + _L2_EPS_CONST
    ratio = threshold / denom
    clipped = ratio < 1.0
    dot = tl.sum(dout * y, axis=1)
    inv_dr = tl.where(norm > 0.0, 1.0 / (denom * norm), 0.0)
    dy_clip = ratio[:, None] * (dout - (dot * inv_dr)[:, None] * y)
    dy = tl.where(clipped[:, None], dy_clip, dout)
    if NEED_DX:
        dx = dy * s[None, :] if HAS_SCALE else dy
        tl.store(dx_ptr + offsets, dx, mask=mask)
    if NEED_DSCALE:
        ds = tl.sum(dy * x, axis=0)
        tl.store(dscale_partial_ptr + (r_block * H + head) * D + cols, ds, mask=col_mask)


def scaled_l2_clip_eager(
    hidden_states: torch.Tensor,
    scale: torch.Tensor | None,
    threshold: float,
    *,
    position_ids: torch.Tensor | None = None,
    log_scaling_alpha: float = 0.0,
    log_scaling_n_floor: float = 1.0,
) -> torch.Tensor:
    input_dtype = hidden_states.dtype
    y = hidden_states.float()
    if scale is not None:
        y = y * scale.float()
    norm = torch.linalg.vector_norm(y, dim=-1, keepdim=True)
    out = (y * (threshold / (norm + _L2_EPS)).clamp(max=1.0)).to(input_dtype)
    if position_ids is not None:
        tau = 1.0 + log_scaling_alpha * torch.log(((position_ids + 1).float() / log_scaling_n_floor).clamp(min=1.0))
        out = (out.float() * tau[..., None, None]).to(input_dtype)
    return out


class _FusedScaledL2Clip(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        scale: torch.Tensor | None,
        position_ids: torch.Tensor | None,
        threshold: float,
        log_alpha: float,
        log_n_floor: float,
    ) -> torch.Tensor:
        # The derivative needs the raw, not the rounded clipped, input. Write a compact copy in the norm CTA.
        x_c = hidden_states
        if x_c.stride(-1) != 1 or x_c.stride(-2) != x_c.shape[-1] or (
            x_c.shape[0] > 1 and x_c.stride(0) != x_c.shape[1] * x_c.stride(1)
        ):
            x_c = x_c.contiguous()
        saved = projection_save_buffer(x_c) if ctx is not None else None
        s_c = scale.contiguous() if scale is not None else None
        p_c = position_ids.contiguous() if position_ids is not None else None
        batch_size, seq_len, num_heads, head_dim = x_c.shape
        n_rows = batch_size * seq_len
        pos_stride_b = p_c.stride(0) if p_c is not None and p_c.ndim == 2 and p_c.shape[0] == batch_size else 0
        out = torch.empty_like(x_c, memory_format=torch.contiguous_format)
        save_norm = ctx is not None
        norm = torch.empty((n_rows, num_heads), device=x_c.device, dtype=torch.float32) if save_norm else None
        block_d = max(16, triton.next_power_of_2(head_dim))
        block_r = min(_L2_ROWS_PER_CTA, max(1, 2048 // block_d))
        if n_rows > 0:
            src = x_c if x_c.is_contiguous() and saved is None else (x_c, x_c.stride(1), saved)
            _scaled_l2_clip_fwd_kernel[(num_heads * triton.cdiv(n_rows, block_r),)](
                src,
                s_c if s_c is not None else x_c,
                p_c if p_c is not None else x_c,
                out,
                norm if save_norm else x_c,
                n_rows,
                seq_len,
                pos_stride_b,
                threshold,
                log_alpha,
                log_n_floor,
                H=num_heads,
                D=head_dim,
                BLOCK_R=block_r,
                BLOCK_D=block_d,
                HAS_SCALE=s_c is not None,
                HAS_LOG_SCALE=p_c is not None,
                SAVE_NORM=save_norm,
                num_warps=4,
            )
        if ctx is not None:
            ctx.save_for_backward(saved if saved is not None else x_c, s_c, p_c, norm)
            ctx.threshold = threshold
            ctx.log_alpha = log_alpha
            ctx.log_n_floor = log_n_floor
            ctx.pos_stride_b = pos_stride_b
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_c, s_c, p_c, norm = ctx.saved_tensors
        dout_c = grad_out.contiguous()
        batch_size, seq_len, num_heads, head_dim = x_c.shape
        n_rows = batch_size * seq_len
        need_dx = ctx.needs_input_grad[0]
        need_dscale = s_c is not None and ctx.needs_input_grad[1]
        dx = torch.empty_like(x_c) if need_dx else None
        block_d = max(16, triton.next_power_of_2(head_dim))
        block_r = min(_L2_ROWS_PER_CTA, max(1, 2048 // block_d))
        n_r_blocks = triton.cdiv(n_rows, block_r)
        dscale_partial = (
            torch.empty((n_r_blocks, num_heads, head_dim), device=x_c.device, dtype=torch.float32)
            if need_dscale
            else None
        )
        if n_rows > 0 and (need_dx or need_dscale):
            _scaled_l2_clip_bwd_kernel[(num_heads * n_r_blocks,)](
                x_c,
                s_c if s_c is not None else x_c,
                p_c if p_c is not None else x_c,
                norm,
                dout_c,
                dx if need_dx else x_c,
                dscale_partial if need_dscale else x_c,
                n_rows,
                seq_len,
                ctx.pos_stride_b,
                ctx.threshold,
                ctx.log_alpha,
                ctx.log_n_floor,
                H=num_heads,
                D=head_dim,
                BLOCK_R=block_r,
                BLOCK_D=block_d,
                HAS_SCALE=s_c is not None,
                HAS_LOG_SCALE=p_c is not None,
                NEED_DX=need_dx,
                NEED_DSCALE=need_dscale,
                num_warps=4,
            )
        dscale = dscale_partial.sum(dim=0).to(s_c.dtype) if need_dscale else None
        return dx, dscale, None, None, None, None


def supports_fused_scaled_l2_clip(
    hidden_states: torch.Tensor,
    scale: torch.Tensor | None,
    position_ids: torch.Tensor | None = None,
) -> bool:
    if (
        not hidden_states.is_cuda
        or hidden_states.ndim != 4
        or hidden_states.dtype not in _FLOAT_DTYPES
        or hidden_states.shape[-1] > 1024
    ):
        return False
    if scale is not None and (
        not scale.is_cuda or scale.dtype not in _FLOAT_DTYPES or scale.shape != hidden_states.shape[-2:]
    ):
        return False
    if position_ids is not None:
        if not position_ids.is_cuda or position_ids.ndim != 2:
            return False
        if position_ids.shape[1] != hidden_states.shape[1] or position_ids.shape[0] not in (1, hidden_states.shape[0]):
            return False
    return True


def fused_scaled_l2_clip(
    hidden_states: torch.Tensor,
    scale: torch.Tensor | None,
    threshold: float,
    *,
    position_ids: torch.Tensor | None = None,
    log_scaling_alpha: float = 0.0,
    log_scaling_n_floor: float = 1.0,
) -> torch.Tensor:
    """Fused Triton per-head ``ScaledL2Clip`` / ``LogScaledL2Clip`` / ``L2Clip`` on CUDA."""
    if not supports_fused_scaled_l2_clip(hidden_states, scale, position_ids) or torch.compiler.is_compiling():
        return scaled_l2_clip_eager(
            hidden_states,
            scale,
            threshold,
            position_ids=position_ids,
            log_scaling_alpha=log_scaling_alpha,
            log_scaling_n_floor=log_scaling_n_floor,
        )
    return run_kernel_function(
        _FusedScaledL2Clip,
        hidden_states,
        scale,
        position_ids,
        float(threshold),
        float(log_scaling_alpha),
        float(log_scaling_n_floor),
    )


@triton.jit(do_not_specialize=["n"])
def _mixed_add_fwd_kernel(a_ptr, b_ptr, out_ptr, n, BLOCK: tl.constexpr):
    idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < n
    a = tl.load(a_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + idx, a + b, mask=mask)


@triton.jit(do_not_specialize=["n"])
def _mixed_add_bwd_kernel(
    dout_ptr, da_ptr, db_ptr, n, NEED_DA: tl.constexpr, NEED_DB: tl.constexpr, BLOCK: tl.constexpr
):
    idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < n
    g = tl.load(dout_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    if NEED_DA:
        tl.store(da_ptr + idx, g, mask=mask)
    if NEED_DB:
        tl.store(db_ptr + idx, g, mask=mask)


class _FusedMixedAdd(torch.autograd.Function):
    """Fused ``(a.float() + b.float()).to(out_dtype)`` with zero saved activations and single-kernel backward."""

    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        a_c = a.contiguous()
        b_c = b.contiguous()
        out = torch.empty(a_c.shape, device=a_c.device, dtype=out_dtype)
        n = a_c.numel()
        if n > 0:
            _mixed_add_fwd_kernel[(triton.cdiv(n, _GATE_BLOCK),)](a_c, b_c, out, n, BLOCK=_GATE_BLOCK)
        if ctx is not None:
            ctx.a_dtype = a_c.dtype
            ctx.b_dtype = b_c.dtype
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        need_da, need_db = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if not (need_da or need_db):
            return None, None, None
        dout_c = grad_out.contiguous()
        da = torch.empty(dout_c.shape, device=dout_c.device, dtype=ctx.a_dtype) if need_da else None
        db = torch.empty(dout_c.shape, device=dout_c.device, dtype=ctx.b_dtype) if need_db else None
        n = dout_c.numel()
        if n > 0:
            _mixed_add_bwd_kernel[(triton.cdiv(n, _GATE_BLOCK),)](
                dout_c,
                da if need_da else dout_c,
                db if need_db else dout_c,
                n,
                NEED_DA=need_da,
                NEED_DB=need_db,
                BLOCK=_GATE_BLOCK,
            )
        return da, db, None


def supports_fused_mixed_add(a: torch.Tensor, b: torch.Tensor, out_dtype: torch.dtype) -> bool:
    return (
        a.is_cuda
        and b.is_cuda
        and a.shape == b.shape
        and a.dtype in _FLOAT_DTYPES
        and b.dtype in _FLOAT_DTYPES
        and out_dtype in _FLOAT_DTYPES
    )


def fused_mixed_add(a: torch.Tensor, b: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    """Fused ``(a.float() + b.float()).to(out_dtype)`` on CUDA; eager fallback on CPU or compile."""
    if not supports_fused_mixed_add(a, b, out_dtype) or torch.compiler.is_compiling():
        return (a.float() + b.float()).to(out_dtype)
    return run_kernel_function(_FusedMixedAdd, a, b, out_dtype)


@triton.jit(do_not_specialize=["n_rows", "eps"])
def _rms_norm_cast_fwd_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    rstd_ptr,
    n_rows,
    eps,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    SAVE_RSTD: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < H
    if isinstance(x_ptr, tl.tuple):
        plane, stride, saved = x_ptr
        x = tl.load(plane + row * stride + cols, mask=mask, other=0.0)
        if saved is not None:
            tl.store(saved + row * H + cols, x, mask=mask)
        x = x.to(tl.float32)
    else:
        x = tl.load(x_ptr + row * H + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / H
    rstd = tl.rsqrt(var + eps)
    if SAVE_RSTD:
        tl.store(rstd_ptr + row, rstd)
    tl.store(y_ptr + row * H + cols, (x * rstd * w).to(y_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _rms_norm_cast_bwd_dx_kernel(
    x_ptr,
    w_ptr,
    rstd_ptr,
    dy_ptr,
    dx_ptr,
    n_rows,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < H
    x = tl.load(x_ptr + row * H + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + row * H + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row)
    dyw = dy * w
    c = tl.sum(dyw * x, axis=0) * (rstd * rstd / H)
    dx = (dyw - x * c) * rstd
    tl.store(dx_ptr + row * H + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask)


class _FusedRMSNormCast(torch.autograd.Function):
    """Fused Gemma-mode RMSNorm + dtype cast ``(rms_norm(x.float()) * w.float()).to(out_dtype)`` for frozen ``w``."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
        orig_shape = x.shape
        hidden = orig_shape[-1]
        x_2d = (x if x.stride(-1) == 1 else x.contiguous()).reshape(-1, hidden)
        save_rstd = ctx is not None
        # Read split K/V directly, saving just the requested plane rather than pinning all three.
        saved = None
        if save_rstd and not x_2d.is_contiguous():
            saved = torch.empty_like(x_2d, memory_format=torch.contiguous_format)
        w_c = weight.contiguous()
        n_rows = x_2d.shape[0]
        y = torch.empty((n_rows, hidden), device=x.device, dtype=out_dtype)
        rstd = torch.empty((n_rows,), device=x.device, dtype=torch.float32) if save_rstd else y
        block_h = triton.next_power_of_2(hidden)
        if n_rows > 0:
            _rms_norm_cast_fwd_kernel[(n_rows,)](
                x_2d if x_2d.is_contiguous() else (x_2d, x_2d.stride(0), saved),
                w_c,
                y,
                rstd,
                n_rows,
                eps,
                H=hidden,
                BLOCK_H=block_h,
                SAVE_RSTD=save_rstd,
                num_warps=8 if block_h >= 2048 else 4,
            )
        if ctx is not None:
            ctx.save_for_backward(saved if saved is not None else x_2d, w_c, rstd)
            ctx.orig_shape = orig_shape
        return y.view(orig_shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None
        x_2d, w_c, rstd = ctx.saved_tensors
        hidden = x_2d.shape[-1]
        n_rows = x_2d.shape[0]
        dy_2d = grad_out.contiguous().view(-1, hidden)
        dx = torch.empty_like(x_2d)
        block_h = triton.next_power_of_2(hidden)
        if n_rows > 0:
            _rms_norm_cast_bwd_dx_kernel[(n_rows,)](
                x_2d,
                w_c,
                rstd,
                dy_2d,
                dx,
                n_rows,
                H=hidden,
                BLOCK_H=block_h,
                num_warps=8 if block_h >= 2048 else 4,
            )
        return dx.view(ctx.orig_shape), None, None, None


def supports_fused_rms_norm_cast(x: torch.Tensor, weight: torch.Tensor, out_dtype: torch.dtype) -> bool:
    return (
        x.is_cuda
        and weight.is_cuda
        and not weight.requires_grad
        and x.ndim >= 2
        and weight.ndim == 1
        and weight.shape[0] == x.shape[-1]
        and 0 < x.shape[-1] <= 8192
        and x.dtype in _FLOAT_DTYPES
        and weight.dtype in _FLOAT_DTYPES
        and out_dtype in _FLOAT_DTYPES
    )


def fused_rms_norm_cast(x: torch.Tensor, weight: torch.Tensor, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
    """Fused RMSNorm + cast ``F.rms_norm(x.float(), (H,), weight.float(), eps).to(out_dtype)`` for frozen ``weight``."""
    if not supports_fused_rms_norm_cast(x, weight, out_dtype) or torch.compiler.is_compiling():
        return torch.nn.functional.rms_norm(x.float(), (x.shape[-1],), weight.float(), eps).to(out_dtype)
    return run_kernel_function(_FusedRMSNormCast, x, weight, float(eps), out_dtype)


def warm_inkling2_elementwise_kernels(
    device: torch.device,
    dtype: torch.dtype,
    scale_dtype: torch.dtype,
    head_shapes: set[tuple[int, int, bool, bool]],
    rms_widths: set[tuple[int, torch.dtype]] | None = None,
) -> None:
    """Pre-compile sigmoid gate mul, mixed add, RMSNorm+cast, and L2-clip kernels before step 1."""
    with torch.inference_mode(False), torch.enable_grad():
        a = torch.zeros((1, 8, 64), device=device, dtype=dtype, requires_grad=True)
        g = torch.zeros((1, 8, 64), device=device, dtype=dtype, requires_grad=True)
        if dtype == torch.bfloat16:
            torch.autograd.grad(three_way_input(a), a, (g, g, g))
        out = fused_sigmoid_gate_mul(a, g)
        torch.autograd.grad(out.sum(), (a, g))
        for x in (a.detach(), torch.zeros(_GATE_BLOCK, device=device, dtype=dtype)):
            sigmoid_gate_mul_bwd_with_recompute_raw(x, x, x, need_da=True, need_dg=True, need_gated=True)

        for out_dt in dict.fromkeys((torch.float32, dtype)):
            ma = torch.zeros((1, 8, 64), device=device, dtype=dtype, requires_grad=True)
            mb = torch.zeros((1, 8, 64), device=device, dtype=torch.float32, requires_grad=True)
            torch.autograd.grad(fused_mixed_add(ma, mb, out_dt).sum(), (ma, mb))
            torch.autograd.grad(fused_mixed_add(ma, ma.clone().detach().requires_grad_(True), out_dt).sum(), (ma,))

        if rms_widths:
            for width, w_dtype in sorted(rms_widths, key=str):
                rx = torch.zeros((1, 8, width), device=device, dtype=torch.float32, requires_grad=True)
                rw = torch.ones((width,), device=device, dtype=w_dtype)
                torch.autograd.grad(fused_rms_norm_cast(rx, rw, 1e-6, dtype).sum(), rx)
                rx2 = torch.zeros((1, 8, width), device=device, dtype=dtype, requires_grad=True)
                torch.autograd.grad(fused_rms_norm_cast(rx2, rw, 1e-6, dtype).sum(), rx2)
                split = rx.new_zeros((1, 8, 3, width), requires_grad=True)[:, :, 1]
                fused_rms_norm_cast(split, rw, 1e-6, dtype)
                with torch.no_grad():
                    fused_rms_norm_cast(split, rw, 1e-6, dtype)

        pos = torch.arange(8, device=device, dtype=torch.long).unsqueeze(0)
        for num_heads, head_dim, has_scale, has_log in sorted(head_shapes):
            x = torch.zeros((1, 8, num_heads, head_dim), device=device, dtype=dtype, requires_grad=True)
            s = torch.ones((num_heads, head_dim), device=device, dtype=scale_dtype) if has_scale else None
            y = fused_scaled_l2_clip(
                x,
                s,
                22.6274,
                position_ids=pos if has_log else None,
                log_scaling_alpha=0.1,
                log_scaling_n_floor=8192.0,
            )
            torch.autograd.grad(y.sum(), x)
            if has_scale:
                packed = x.new_zeros((1, 8, num_heads * 2, head_dim))
                view = packed[:, :, :num_heads].requires_grad_()
                fused_scaled_l2_clip(view, s, 22.6274, position_ids=pos if has_log else None)
                gate = view.flatten(2)
                a = torch.zeros_like(gate, memory_format=torch.contiguous_format)
                sigmoid_gate_mul_fwd_raw(a, gate, torch.empty_like(a))
