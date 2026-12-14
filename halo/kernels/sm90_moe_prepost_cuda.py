"""Vectorized dense Inkling-2-Mini expert transforms for Hopper and the SM86 parity path."""

from __future__ import annotations

import ctypes
import hashlib
import logging
import os
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path

import torch

logger = logging.getLogger(__name__)

_CUDA = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <type_traits>

namespace {
constexpr int I = 1152, H = 2 * I, K = 8, Packs = I / 16, Block = H / 8;
#if __CUDA_ARCH__ >= 900
constexpr int GluBlocks = 3, CastBlocks = 5, BwdBlocks = 4, ReduceBlocks = 7;
#else
constexpr int GluBlocks = 0, CastBlocks = 0, BwdBlocks = 0, ReduceBlocks = 0;
#endif
using byte = unsigned char;
using bf = unsigned short;
using vec16 = float[16];
using vec = float[8];

__device__ __forceinline__ void load_bf(const bf *p, float *x) {
    uint4 v = __ldg(reinterpret_cast<const uint4 *>(p));
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        x[i] = __uint_as_float(unsigned(reinterpret_cast<bf *>(&v)[i]) << 16);
}

__device__ __forceinline__ bf round_bf(float x) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(x));
}

template<int Size>
__device__ __forceinline__ void scale_channels(float (&x)[Size], const float *p) {
    #pragma unroll
    for (int i = 0; i < Size / 4; ++i) {
        float4 s = __ldg(reinterpret_cast<const float4 *>(p) + i);
        x[4*i] *= s.x;
        x[4*i+1] *= s.y;
        x[4*i+2] *= s.z;
        x[4*i+3] *= s.w;
    }
}

__device__ __forceinline__ void decode_fp8(uint2 v, float scale, vec &x) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
#if __CUDA_ARCH__ >= 900
        __half2_raw pair = __nv_cvt_fp8x2_to_halfraw2(reinterpret_cast<bf *>(&v)[i], __NV_E4M3);
        x[2*i] = __half2float(__ushort_as_half(pair.x)) * scale;
        x[2*i+1] = __half2float(__ushort_as_half(pair.y)) * scale;
#else
        #pragma unroll
        for (int k = 2*i; k < 2*i+2; ++k) {
            unsigned b = reinterpret_cast<byte *>(&v)[k];
            bf bits = ((b & 127) << 7) | ((b & 128) << 8);
            x[k] = (b & 127) == 127 ? __int_as_float(0x7fffffff) : __half2float(__ushort_as_half(bits)) * 256.f * scale;
        }
#endif
    }
}

// Match Triton's division and sigmoid, including the rounding before ex2.
__device__ __forceinline__ float divide(float a, float b) {
    float r;
    asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float sigmoid(float x) {
    float e;
    asm("ex2.approx.f32 %0, %1;" : "=f"(e) : "f"(-x * 0x1.715476p0f));
    return divide(1.f, 1.f + e);
}

__device__ __forceinline__ float fast_tanh(float x) {
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(x));
    return t;
}

#if __CUDA_ARCH__ < 900
// quantize clamps to the finite E4M3 range before this software conversion.
__device__ __forceinline__ byte encode(float x) {
    float m = fabsf(x);
    unsigned bits = __float_as_uint(m);
    unsigned normal = ((bits + ((1u << 19) - 1) + ((bits >> 20) & 1)) >> 20) - ((127 - 7) << 3);
    unsigned sub = __float_as_uint(m + 0x1p14f) & 15;
    return ((__float_as_uint(x) >> 24) & 128) | (m < 0x1p-6f ? sub : normal);
}
#endif

template<int Size>
__device__ __forceinline__ auto quantize(const float (&x)[Size], float inv) {
    static_assert(Size == 8 || Size == 16);
    std::conditional_t<Size == 8, uint2, uint4> v;
    #pragma unroll
    for (int i = 0; i < Size / 2; ++i) {
        // The gradient floor is zero. Match Triton tl.clamp (min with +448 first, then max with -448) on 0 * inf.
        float a = fminf(448.f, x[2*i] * inv), b = fminf(448.f, x[2*i+1] * inv);
#if __CUDA_ARCH__ >= 900
        // SATFINITE supplies the lower clamp after fminf has mapped NaN to +448.
        bf pair;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(pair) : "f"(a), "f"(b));
        reinterpret_cast<bf *>(&v)[i] = pair;
#else
        reinterpret_cast<byte *>(&v)[2*i] = encode(fmaxf(-448.f, a));
        reinterpret_cast<byte *>(&v)[2*i+1] = encode(fmaxf(-448.f, b));
#endif
    }
    return v;
}

template<int Size>
__device__ __forceinline__ float amax(const float (&x)[Size]) {
    float m = 0.f;
    #pragma unroll
    for (int i = 0; i < Size; ++i) m = fmaxf(m, fabsf(x[i]));
    return m;
}

__device__ __forceinline__ void load_pair(const bf *p, vec16 &x) {
    load_bf(p, x);
    load_bf(p + 8, x + 8);
}

// Eight warps cover the row prefixes. Warp nine splits into independent 8- or 16-lane tails.
template<int Width>
struct Row {
    static constexpr int Main = Width & ~31, Tail = Width - Main, Rows = 32 / Tail, Warps = Main / 32 + 1;
    static_assert(Rows * Width == Block);
    int group, t, r;
    bool valid;
    unsigned mask;

    static int blocks(int rows) { return (rows + Rows - 1) / Rows; }

    __device__ Row(int rows) {
        int id = threadIdx.x;
        bool tail = id >= Rows * Main;
        group = tail ? (id & 31) / Tail : id / Main;
        t = tail ? Main + id % Tail : id % Main;
        mask = tail ? ((1u << Tail) - 1) << (Tail * group) : 0xffffffffu;
        // The last CTA may be short. Keep every lane live until the barrier, but never store a padded row.
        int index = blockIdx.x * Rows + group;
        valid = index < rows;
        r = min(index, rows - 1);
    }

    __device__ void reduce_max(float m, float *s) const {
        // Absolute maxima are nonnegative, so REDUX can compare their unsigned bits.
        unsigned bits = __reduce_max_sync(mask, __float_as_uint(m));
        if (!(t & 31)) s[t / 32] = __uint_as_float(bits);
    }

    __device__ float peak(const float *s, float floor) const {
        float m = fmaxf(fmaxf(s[0], s[1]), fmaxf(s[2], floor));
        if constexpr (Warps == 5) m = fmaxf(m, fmaxf(s[3], s[4]));
        return m;
    }

    __device__ float scale(const float *s, float floor, float *out) const {
        float m = peak(s, floor);
        if (!t) __stcs(out, divide(m, 448.f));
        return divide(448.f, m);
    }
};

using GluRow = Row<Packs>;
using PairRow = Row<2 * Packs>;

template<bool Save>
__global__ void __launch_bounds__(Block, Save ? GluBlocks : CastBlocks) glu(
        const bf *__restrict__ in, uint4 *__restrict__ out, float *scale,
        uint4 *__restrict__ saved, float *sf, float4 caps, float floor, int rows) {
    GluRow row(rows);
    const int r = row.r, t = row.t, j = 2*r*Packs + t;
    vec16 g, u, y;
    load_pair(in + j * 16, g);
    load_pair(in + j * 16 + I, u);
    __shared__ float peaks[GluRow::Rows][Save ? 3 : 1][GluRow::Warps];
    auto s = peaks[row.group];
    #pragma unroll
    for (int k = 0; k < 16; ++k)
        y[k] = (caps.x * fast_tanh(g[k] * caps.y)) * sigmoid(g[k]) * (caps.z * fast_tanh(u[k] * caps.w));
    if (Save) {
        row.reduce_max(amax(g), s[1]);
        row.reduce_max(amax(u), s[2]);
    }
    row.reduce_max(amax(y), s[0]);
    __syncthreads();
    if (!row.valid) return;
    if (Save) {
        float mg = row.peak(s[1], floor), mu = row.peak(s[2], floor);
        if (!t) __stcs(reinterpret_cast<float2 *>(sf) + r, make_float2(divide(mg, 448.f), divide(mu, 448.f)));
        __stcs(saved + j, quantize(g, divide(448.f, mg)));
        __stcs(saved + j + Packs, quantize(u, divide(448.f, mu)));
    }
    __stcs(out + r * Packs + t, quantize(y, row.scale(s[0], floor, scale + r)));
}

// Preserve the split reduction's FP32 addition order before rounding d_weights to BF16.
__device__ __forceinline__ void router_dot(const PairRow &row, const vec &y, const vec &grad, float *s) {
    int t = row.t;
    if (t < 128) {
        float v = __fmaf_rn(y[0], grad[0], __fmul_rn(y[1], grad[1]));
        #pragma unroll
        for (int k = 2; k < 8; ++k) v = __fmaf_rn(y[k], grad[k], v);
        #pragma unroll
        for (int i = 16; i; i >>= 1) v += __shfl_xor_sync(row.mask, v, i);
        if (!(t & 31)) s[t >> 5] = v;
    } else {
        // Each group of four vector lanes represents one 32-element tail warp.
        vec p;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float other = __shfl_xor_sync(row.mask, __fmul_rn(y[k], grad[k]), 2);
            float v = __fmaf_rn(y[k], grad[k], other);
            p[k] = v + __shfl_xor_sync(row.mask, v, 1);
        }
        #pragma unroll
        for (int i = 4; i; i >>= 1) {
            #pragma unroll
            for (int k = 0; k < i; k++) p[k] += p[k+i];
        }
        if (!(t & 3)) s[4 + (t - 128) / 4] = p[0];
    }
}

__device__ __forceinline__ float sum4(const float *s) {
    return (s[0] + s[2]) + (s[1] + s[3]);
}

// Adjacent lanes compute eight gate/up pairs each to preserve router_dot's reduction order.
// Swap the middle two 64-bit words to give one lane 16 gates and its neighbor 16 ups, or vice versa.
__device__ __forceinline__ uint4 exchange(const PairRow &row, uint4 data) {
    bool odd = row.t & 1;
    uint2 v = odd ? make_uint2(data.x, data.y) : make_uint2(data.z, data.w);
    v.x = __shfl_xor_sync(row.mask, v.x, 1);
    v.y = __shfl_xor_sync(row.mask, v.y, 1);
    return odd ? make_uint4(v.x, v.y, data.z, data.w) : make_uint4(data.x, data.y, v.x, v.y);
}

template<bool Fp8, bool Scale>
__global__ void __launch_bounds__(Block, BwdBlocks) glu_bwd(
        const void *__restrict__ in, const bf *__restrict__ grad, const float *sf, const short *expert,
        const float *__restrict__ ws, const float *weight, const int *slot, void *dw, bool dw_float,
        uint4 *__restrict__ out, float *scale, float4 caps, float floor, int rows) {
    PairRow row(rows);
    const int r = row.r, t = row.t, j = 4*r*Packs + t;
    const int pair = j / 2 + (t & 1) * Packs;
    vec g, u, dy, y, dg, du;
    if (Fp8) {
        float2 scales = __ldg(reinterpret_cast<const float2 *>(sf) + r);
        uint4 data = exchange(row, __ldg(static_cast<const uint4 *>(in) + pair));
        decode_fp8(make_uint2(data.x, data.y), scales.x, g);
        decode_fp8(make_uint2(data.z, data.w), scales.y, u);
    } else {
        load_bf(static_cast<const bf *>(in) + j*8, g);
        load_bf(static_cast<const bf *>(in) + j*8 + I, u);
    }
    load_bf(grad + r*I + t*8, dy);
    float w = weight ? __ldg(weight + r) : 1.f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float tg = fast_tanh(g[k] * caps.y), tu = fast_tanh(u[k] * caps.w);
        float sig = sigmoid(g[k]), gs = (caps.x * tg) * sig, uc = caps.z * tu;
        float d = dy[k] * w;
        y[k] = gs * uc;
        dg[k] = d * uc * __fmaf_rn(__fmaf_rn(-tg, tg, 1.f), sig, __fmul_rn(gs, 1.f - sig));
        du[k] = d * gs * __fmaf_rn(-tu, tu, 1.f);
    }
    if (Scale) {
        const float *p = ws + __ldg(expert + r)*H + t*8;
        scale_channels(dg, p);
        scale_channels(du, p + I);
    }
    __shared__ float peaks[PairRow::Rows][PairRow::Warps], sums[PairRow::Rows][8];
    float *s = peaks[row.group], *dots = sums[row.group];
    if (dw) router_dot(row, y, dy, dots);
    row.reduce_max(fmaxf(amax(dg), amax(du)), s);
    __syncthreads();
    if (!row.valid) return;
    float inv = row.scale(s, floor, scale + r);
    uint2 a = quantize(dg, inv), b = quantize(du, inv);
    __stcs(out + pair, exchange(row, make_uint4(a.x, a.y, b.x, b.y)));
    if (dw && !t) {
        bf v = round_bf(sum4(dots) + sum4(dots+4));
        int index = __ldg(slot + r);
        if (dw_float) __stcs(static_cast<float *>(dw) + index, __uint_as_float(unsigned(v) << 16));
        else __stcs(static_cast<bf *>(dw) + index, v);
    }
}

// Each aligned route row holds exactly two int4s. The unrolled loops reuse each load four times.
__device__ __forceinline__ int route_at(const int *route, int row, int k, int bits) {
    int4 pack = __ldg(reinterpret_cast<const int4 *>(route + row*K) + k/4);
    return reinterpret_cast<const int *>(&pack)[k%4] >> bits;
}

template<bool Fanout>
__global__ void __launch_bounds__(Block) gather(
        const bf *in, const int *route, const float *weight, const short *expert, const float *ws,
        uint4 *out, float *scale, int bits, float floor, int rows) {
    PairRow row(rows);
    const int r = row.r, t = row.t, tok = Fanout ? r : __ldg(route + r);
    vec16 x;
    load_pair(in + tok*H + t*16, x);
    if (!Fanout && weight) {
        float w = __ldg(weight + r);
        #pragma unroll
        for (int k = 0; k < 16; ++k) x[k] *= w;
    }
    if (!Fanout && ws) scale_channels(x, ws + __ldg(expert + r)*H + t*16);
    __shared__ float peaks[PairRow::Rows][PairRow::Warps];
    float *s = peaks[row.group];
    row.reduce_max(amax(x), s);
    __syncthreads();
    if (!row.valid) return;
    float m = row.peak(s, floor);
    uint4 a = quantize(x, divide(448.f, m));
    float sf = divide(m, 448.f);
    #pragma unroll
    for (int k = 0; k < (Fanout ? K : 1); ++k) {
        int dst = Fanout ? route_at(route, r, k, bits) : r;
        __stcs(out + dst*2*Packs + t, a);
        if (!t) __stcs(scale + dst, sf);
    }
}

template<bool Weighted>
__global__ void __launch_bounds__(Block, ReduceBlocks) reduce(
        const bf *in, const int *route, const float *weights, uint4 *out, int bits) {
    const int r = blockIdx.x, t = threadIdx.x;
    vec acc = {};
    #pragma unroll
    for (int k = 0; k < K; ++k) {
        int p = route_at(route, r, k, bits);
        float w = Weighted ? __ldg(weights + p) : 1.f;
        vec x;
        load_bf(in + p*H + t*8, x);
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            acc[j] = Weighted ? __fmaf_rn(w, x[j], acc[j]) : acc[j] + x[j];
    }
    uint4 v;
    #pragma unroll
    for (int j = 0; j < 8; ++j) reinterpret_cast<bf *>(&v)[j] = round_bf(acc[j]);
    __stcs(out + r*Block + t, v);
}

// Transpose 32x32 packed 4x4 tiles. The extra column keeps the shared reads bank-disjoint.
__global__ void transpose(const unsigned *src, unsigned *dst, int rows, int cols) {
    __shared__ uint4 tile[32][33];
    int x = threadIdx.x, base = blockIdx.z * rows * cols / 4;
    src += base + blockIdx.y * 32 * cols + blockIdx.x * 32 + x;
    dst += base + blockIdx.x * 32 * rows + blockIdx.y * 32 + x;
    #pragma unroll
    for (int i = 0; i < 32; i += 8) {
        int y = threadIdx.y + i;
        const unsigned *p = src + y * cols;
        tile[y][x] = make_uint4(p[0], p[cols/4], p[cols/2], p[3*cols/4]);
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 32; i += 8) {
        int y = threadIdx.y + i;
        uint4 a = tile[x][y];
        unsigned ab0 = __byte_perm(a.x,a.y,0x5140), ab1 = __byte_perm(a.x,a.y,0x7362);
        unsigned cd0 = __byte_perm(a.z,a.w,0x5140), cd1 = __byte_perm(a.z,a.w,0x7362);
        unsigned *q = dst + y * rows;
        __stcs(q, __byte_perm(ab0,cd0,0x5410));
        __stcs(q + rows/4, __byte_perm(ab0,cd0,0x7632));
        __stcs(q + rows/2, __byte_perm(ab1,cd1,0x5410));
        __stcs(q + 3*rows/4, __byte_perm(ab1,cd1,0x7632));
    }
}
} // namespace

extern "C" int moe_glu(cudaStream_t stream, int rows, const bf *in, uint4 *out, float *scale, uint4 *saved,
                       float *sf, float gc, float ig, float uc, float iu, float floor) {
    float4 caps = make_float4(gc, ig, uc, iu);
    auto kernel = saved ? glu<true> : glu<false>;
    kernel<<<GluRow::blocks(rows), Block, 0, stream>>>(in, out, scale, saved, sf, caps, floor, rows);
    return cudaGetLastError();
}
extern "C" int moe_bwd(cudaStream_t stream, int rows, const void *in, const bf *grad, const float *sf,
                       const short *expert, const float *ws, const float *w, const int *slot, void *dw,
                       uint4 *out, float *scale, int dw_float, float gc, float ig, float uc, float iu, float floor) {
    auto kernel = sf ? (ws ? glu_bwd<true, true> : glu_bwd<true, false>)
                     : (ws ? glu_bwd<false, true> : glu_bwd<false, false>);
    kernel<<<PairRow::blocks(rows), Block, 0, stream>>>(
        in, grad, sf, expert, ws, w, slot, dw, dw_float, out, scale, make_float4(gc, ig, uc, iu), floor, rows);
    return cudaGetLastError();
}
extern "C" int moe_gather(cudaStream_t stream, int rows, const bf *in, const int *route, const float *w,
                          const short *expert, const float *ws, uint4 *out, float *scale, int bits, int fan, float floor) {
    auto kernel = fan ? gather<true> : gather<false>;
    kernel<<<PairRow::blocks(rows), Block, 0, stream>>>(in, route, w, expert, ws, out, scale, bits, floor, rows);
    return cudaGetLastError();
}
extern "C" int moe_reduce(cudaStream_t stream, int rows, const bf *in, const int *route, const float *w,
                          uint4 *out, int bits) {
    if (w) reduce<true><<<rows, Block, 0, stream>>>(in, route, w, out, bits);
    else reduce<false><<<rows, Block, 0, stream>>>(in, route, w, out, bits);
    return cudaGetLastError();
}
extern "C" int moe_transpose(cudaStream_t stream, int experts, const unsigned *in, unsigned *out, int rows, int cols) {
    transpose<<<dim3(cols/128, rows/128, experts), dim3(32,8), 0, stream>>>(in, out, rows, cols);
    return cudaGetLastError();
}
"""

_libraries: dict[tuple[int, int], ctypes.CDLL | None] = {}
_build_lock = threading.Lock()


def _find_nvcc() -> str | None:
    for cand in (
        shutil.which("nvcc"),
        os.path.join(os.environ.get("CUDA_HOME", "/usr/local/cuda"), "bin", "nvcc"),
        "/usr/local/cuda/bin/nvcc",
    ):
        if cand and os.access(cand, os.X_OK):
            return cand
    return None


def _build(capability: tuple[int, int]) -> ctypes.CDLL | None:
    nvcc = _find_nvcc()
    if not nvcc:
        logger.warning("nvcc unavailable; using Triton MoE transforms")
        return None
    arch = "sm_90a" if capability == (9, 0) else "sm_86"
    flags = ["-O3", f"-arch={arch}"]
    digest = hashlib.sha256((" ".join(flags) + "\n" + _CUDA).encode()).hexdigest()[:16]
    cache_dir = Path(tempfile.gettempdir()) / "halo_sm90_cuda"
    cache_dir.mkdir(parents=True, exist_ok=True)
    so_path = cache_dir / f"halo_moe_prepost_{arch}_{digest}.so"
    if not so_path.is_file():
        cu_path = cache_dir / f"halo_moe_prepost_{arch}_{digest}.{os.getpid()}.cu"
        tmp_so = cache_dir / f"halo_moe_prepost_{arch}_{digest}.{os.getpid()}.so"
        try:
            cu_path.write_text(_CUDA, encoding="utf-8")
            proc = subprocess.run(
                [nvcc, "-shared", "-Xcompiler", "-fPIC", *flags, str(cu_path), "-o", str(tmp_so)],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                logger.warning("nvcc failed for moe_prepost %s: %s", arch, (proc.stderr or proc.stdout)[-800:])
                return None
            os.replace(tmp_so, so_path)
        finally:
            cu_path.unlink(missing_ok=True)
            tmp_so.unlink(missing_ok=True)
    lib = ctypes.CDLL(str(so_path))
    ptr, integer, scalar = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
    prefix = [ptr, integer]
    lib.moe_glu.argtypes = prefix + [ptr] * 5 + [scalar] * 5
    lib.moe_bwd.argtypes = prefix + [ptr] * 10 + [integer] + [scalar] * 5
    lib.moe_gather.argtypes = prefix + [ptr] * 7 + [integer, integer, scalar]
    lib.moe_reduce.argtypes = prefix + [ptr] * 4 + [integer]
    lib.moe_transpose.argtypes = prefix + [ptr] * 2 + [integer, integer]
    return lib


def get_moe_prepost_cuda(device: torch.device) -> ctypes.CDLL | None:
    """Cache the first eager build; never import the compiler or wait on a build during capture."""
    if device.type != "cuda" or device.index not in (None, torch.cuda.current_device()):
        return None
    capability = torch.cuda.get_device_capability(device)
    if capability not in ((8, 6), (9, 0)):
        return None
    if capability not in _libraries:
        if torch.cuda.is_current_stream_capturing():
            return None
        with _build_lock:
            if capability not in _libraries:
                _libraries[capability] = _build(capability)
    return _libraries[capability]


def launch(name: str, rows: int, tensors: tuple[torch.Tensor | None, ...], *args: int | float) -> bool:
    """Launch on the caller's stream, declining unaligned, strided or unsupported inputs before passing raw pointers."""
    src = tensors[0]
    if not rows or src is None or src.numel() >= 2**31:
        return False
    lib = get_moe_prepost_cuda(src.device)
    if lib is None:
        return False
    pointers = []
    for tensor in tensors:
        if tensor is None:
            pointers.append(None)
            continue
        if tensor.device != src.device or not tensor.is_contiguous():
            return False
        ptr = tensor.data_ptr()
        if ptr % 16:
            return False
        pointers.append(ptr)
    status = getattr(lib, name)(torch.cuda.current_stream().cuda_stream, rows, *pointers, *args)
    if status:
        raise RuntimeError(f"{name} CUDA launch failed with error {status}")
    return True


def supports_route_scaling(rows, weights, experts, scales) -> bool:
    """Check the packed scalar and vector types used by both route-dependent casts."""
    if weights is not None and (weights.dtype != torch.float32 or weights.numel() != rows):
        return False
    return (
        experts is None
        or scales is None
        or (
            experts.dtype == torch.int16
            and experts.numel() == rows
            and scales.dtype == torch.float32
            and scales.ndim == 2
            and scales.shape[1] == 2304
        )
    )


def reduce_topk(src, route, weights, out, k_bits: int) -> bool:
    """Reduce eight packed direct routes per token, with or without router weighting."""
    return (
        src.shape == (route.numel(), 2304)
        and src.dtype == out.dtype == torch.bfloat16
        and route.shape[1] == 8
        and route.dtype == torch.int32
        and (weights is None or (weights.dtype == torch.float32 and weights.numel() == route.numel()))
        and launch("moe_reduce", route.shape[0], (src, route, weights, out), k_bits)
    )
