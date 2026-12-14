"""Vectorized Inkling-2-Mini residual, gate and static convolution kernels for Ampere and Hopper."""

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

_WIDTH = 2304
_SOURCE = r"""
#include <cuda_runtime.h>

constexpr int D = 2304, Threads = D/8, Warps = Threads/32;
using I = long long;
using B = unsigned short;
#define DEV __device__ __forceinline__

// Match Triton's div.full and exp lowering, without enabling fast math for the rest of the kernel.
DEV float divide(float a, float b) {
    float c;
    asm("div.full.f32 %0, %1, %2;" : "=f"(c) : "f"(a), "f"(b));
    return c;
}
DEV float exponential(float x) {
    return __expf(x);
}
DEV B round_bf(float x) {
    B y;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(y) : "f"(x));
    return y;
}
DEV float bf(float x) {
    return __uint_as_float(unsigned(round_bf(x)) << 16);
}

template<int V> struct Vec { float v[V]; };

DEV Vec<8> unpack(uint4 p) {
    Vec<8> x;
    unsigned pairs[4] = {p.x,p.y,p.z,p.w};
    #pragma unroll
    for (int i=0; i<4; ++i) {
        x.v[2*i] = __uint_as_float(pairs[i] << 16);
        x.v[2*i+1] = __uint_as_float(pairs[i] & 0xffff0000u);
    }
    return x;
}
DEV unsigned pack_pair(float lo, float hi) {
    unsigned pair;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(pair) : "f"(hi), "f"(lo));
    return pair;
}
DEV uint4 pack(Vec<8> x) {
    return make_uint4(pack_pair(x.v[0],x.v[1]),pack_pair(x.v[2],x.v[3]),
                      pack_pair(x.v[4],x.v[5]),pack_pair(x.v[6],x.v[7]));
}

template<int V> DEV Vec<V> load(const void *ptr, I offset, bool bfloat) {
    Vec<V> r;
    if (bfloat) {
        const B *p=static_cast<const B*>(ptr)+offset;
        if constexpr (V==8) return unpack(__ldg(reinterpret_cast<const uint4*>(p)));
        else if constexpr (V==4) {
            uint2 v=__ldg(reinterpret_cast<const uint2*>(p));
            r={{__uint_as_float(v.x<<16),__uint_as_float(v.x&0xffff0000u),
                __uint_as_float(v.y<<16),__uint_as_float(v.y&0xffff0000u)}};
        } else {
            static_assert(V==2);
            unsigned v=__ldg(reinterpret_cast<const unsigned*>(p));
            r={{__uint_as_float(v<<16),__uint_as_float(v&0xffff0000u)}};
        }
    } else {
        const float *p=static_cast<const float*>(ptr)+offset;
        if constexpr (V==2) {
            float2 v=__ldg(reinterpret_cast<const float2*>(p));
            r={{v.x,v.y}};
        } else {
            #pragma unroll
            for (int i=0; i<V; i+=4) {
                float4 v=__ldg(reinterpret_cast<const float4*>(p+i));
                r.v[i]=v.x; r.v[i+1]=v.y; r.v[i+2]=v.z; r.v[i+3]=v.w;
            }
        }
    }
    return r;
}
// Mark write-only vectors evict-first.
DEV void store(void *ptr, I offset, Vec<8> x, bool bfloat) {
    if (bfloat) {
        __stcs(reinterpret_cast<uint4*>(static_cast<B*>(ptr)+offset),pack(x));
    } else {
        float4 *p = reinterpret_cast<float4*>(static_cast<float*>(ptr) + offset);
        __stcs(p,make_float4(x.v[0],x.v[1],x.v[2],x.v[3]));
        __stcs(p+1,make_float4(x.v[4],x.v[5],x.v[6],x.v[7]));
    }
}
DEV float warp_sum(float s) {
    #pragma unroll
    for (int i=16; i; i/=2) s += __shfl_xor_sync(~0u, s, i);
    return s;
}

// Match the split gate's 2048 + 256 reduction tree.
template<int W, int V> struct Row {
    static constexpr int L = 64/W, H = 8/W;
    float x[L+H];
    DEV Row() {}
    DEV Row(const void *ptr, I base, bool is_bf) {
        int t = threadIdx.x % (32*W);
        #pragma unroll
        for (int i=0; i<L; i+=V) {
            auto v = load<V>(ptr, base + i*32*W + t*V, is_bf);
            #pragma unroll
            for (int j=0; j<V; ++j) x[i+j] = v.v[j];
        }
        auto tail = load<H>(ptr, base + 2048 + t*H, is_bf);
        #pragma unroll
        for (int j=0; j<H; ++j) x[L+j] = tail.v[j];
    }
};
DEV float finish(const float *p) {
    return ((p[0]+p[2])+(p[1]+p[3])) + ((p[4]+p[6])+(p[5]+p[7]));
}

struct Residual {
    const void *blocks, *partial, *query, *last;
    float *out, *weights, *inv;
    const float *cached, *grad;
    void *db, *dp, *dl;
    const void *skip;
    I stride, step;
    int blocks_n, partial_bf, blocks_bf;
    float eps;
    __host__ __device__ int history_size() const {
        int states=blocks_n+partial_bf;
        return blocks_bf && states<=10 ? states : 0;
    }
    DEV void stage(uint4 *cache, int states) const {
        const I row=blockIdx.x;
        for (int m=0; m<states; ++m) {
            const B *p;
            if (m==blocks_n) p=static_cast<const B*>(partial)+row*D;
            else if (last && m==blocks_n-1) p=static_cast<const B*>(last)+row*D;
            else p=static_cast<const B*>(blocks)+row*stride+m*step;
            unsigned dst=__cvta_generic_to_shared(cache+m*Threads+threadIdx.x);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
                         "r"(dst), "l"(p+threadIdx.x*8) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
    DEV Vec<8> state(int m, int col, const uint4 *cache=nullptr, int states=0) const {
        if (m<states) return unpack(cache[m*Threads+col/8]);
        I row = blockIdx.x;
        if (m == blocks_n) return load<8>(partial,row*D+col,partial_bf);
        if (last && m == blocks_n-1) return load<8>(last,row*D+col,blocks_bf);
        return load<8>(blocks,row*stride+m*step+col,blocks_bf);
    }
};
static_assert(sizeof(Residual)==136);

DEV float dot8(Vec<8> a, Vec<8> b) {
    float s=0;
    #pragma unroll
    for (int i=0; i<8; ++i) s=fmaf(a.v[i],b.v[i],s);
    return s;
}
DEV float finish9(const float *p) {
    return (((p[0]+p[1])+(p[2]+p[3]))+((p[4]+p[5])+(p[6]+p[7])))+p[8];
}
template<bool BF> struct Query {
    Vec<8> value;
    DEV void read(const void *ptr, int col) { value=load<8>(ptr,col,false); }
    DEV Vec<8> get() const { return value; }
};
template<> struct Query<true> {
    uint4 value;
    DEV void read(const void *ptr, int col) { value=__ldg(static_cast<const uint4*>(ptr)+col/8); }
    DEV Vec<8> get() const { return unpack(value); }
};
constexpr float ScoreScale = 1.f/48.f;

// Each lane prefetches its history before the serial online softmax. Only the
// alternating dot banks communicate across warps.
template<int Q, bool BF, bool Staged=false>
__global__ __launch_bounds__(Threads, BF || Staged ? 2 : 1) void residual_forward(Residual a) {
    extern __shared__ uint4 cache[];
    const int t=threadIdx.x, lane=t%32, col=t*8, count=a.blocks_n+1;
    if constexpr (Staged) a.stage(cache,count);
    const I token=blockIdx.x, start=token*count;
    __shared__ float dots[2][Q+1][Warps];
    Query<BF> query[Q];
    Vec<8> acc[Q]={};
    float mx=0, total=0, score=0, inv=0;
    #pragma unroll
    for (int q=0; q<Q; ++q) query[q].read(a.query,q*D+col);
    if constexpr (Staged) asm volatile("cp.async.wait_group 0;" ::: "memory");
    for (int m=0; m<count; ++m) {
        auto x=Staged ? unpack(cache[m*Threads+t]) : a.state(m,col);
        const bool cached=!Staged && a.cached && m<a.blocks_n;
        float (*bank)[Warps]=dots[m&1];
        if (!cached) {
            float sq=warp_sum(dot8(x,x));
            if (!lane) bank[Q][t/32]=sq;
        }
        #pragma unroll
        for (int q=0; q<Q; ++q) {
            float d=warp_sum(dot8(x,query[q].get()));
            if (!lane) bank[q][t/32]=d;
        }
        __syncthreads();
        // One lane per dot in each warp; broadcast the same totals to all nine warps.
        float sum=lane<Q+(!cached) ? finish9(bank[lane]) : 0.f;
        float norm=__shfl_sync(~0u,sum,Q);
        float r=cached ? __ldg(a.cached+start+m) : rsqrtf(fmaf(norm,1.f/D,a.eps));
        if (t==m) inv=r;
        // Lanes 0..Q-1 track separate softmaxes. Keep one score per thread for backward.
        float sc=__fmul_rn(sum,r*ScoreScale);
        float top=m ? fmaxf(mx,sc) : sc;
        float alpha=m ? exponential(mx-top) : 0.f;
        float p=exponential(sc-top);
        total=fmaf(total,alpha,p);
        mx=top;
        float saved=__shfl_sync(~0u,sc,t%Q);
        if (t/Q==m) score=saved;
        #pragma unroll
        for (int q=0; q<Q; ++q) {
            float beta=__shfl_sync(~0u,p*r,q), decay=__shfl_sync(~0u,alpha,q);
            #pragma unroll
            for (int i=0; i<8; ++i) acc[q].v[i]=fmaf(beta,x.v[i],acc[q].v[i]*decay);
        }
    }
    float recip=divide(1.f,total);
    float peak=__shfl_sync(~0u,mx,t%Q), norm=__shfl_sync(~0u,recip,t%Q);
    if (t<count) a.inv[start+t]=inv;
    if (t<count*Q) a.weights[start*Q+t]=exponential(score-peak)*norm;
    #pragma unroll
    for (int q=0; q<Q; ++q) {
        float inv_sum=__shfl_sync(~0u,recip,q);
        #pragma unroll
        for (int i=0; i<8; ++i) acc[q].v[i]*=inv_sum;
        store(a.out,(token*Q+q)*D+col,acc[q],false);
    }
}

// Four 512-element stripes and a 256-element tail cover a row with two warps.
__global__ void residual_forward_q1(Residual a) {
    using R = Row<2,8>;
    const int t=threadIdx.x, count=a.blocks_n+1;
    const I row=blockIdx.x, start=row*count;
    __shared__ float2 dots[2];
    R query(a.query,0,true), acc;
    #pragma unroll
    for (int i=0; i<36; ++i) acc.x[i]=0.f;
    float mx=0, total=0, score=0, inv=0;
    for (int m=0; m<count; ++m) {
        const bool partial=m==a.blocks_n, last=a.last && m==a.blocks_n-1;
        const bool cached=a.cached && !partial;
        const void *ptr=partial ? a.partial : (last ? a.last : a.blocks);
        R x(ptr,partial || last ? row*D : row*a.stride+m*a.step,!partial || a.partial_bf);
        float d[4]={}, s[4]={};
        #pragma unroll
        for (int i=0; i<36; ++i) {
            d[i%4]=fmaf(x.x[i],query.x[i],d[i%4]);
            if (!cached) s[i%4]=fmaf(x.x[i],x.x[i],s[i%4]);
        }
        float dot=warp_sum((d[0]+d[2])+(d[1]+d[3]));
        float sq=cached ? 0.f : warp_sum((s[0]+s[2])+(s[1]+s[3]));
        if (!(t%32)) dots[t/32]=make_float2(dot,sq);
        __syncthreads();
        float r=cached ? __ldg(a.cached+start+m) : rsqrtf(divide(dots[0].y+dots[1].y,D)+a.eps);
        float sc=(dots[0].x+dots[1].x)*(r*ScoreScale);
        __syncthreads();
        if (t==m) { inv=r; score=sc; }
        float top=m ? fmaxf(mx,sc) : sc;
        float alpha=m ? exponential(mx-top) : 0.f, p=exponential(sc-top);
        total=fmaf(total,alpha,p);
        mx=top;
        #pragma unroll
        for (int i=0; i<36; ++i) acc.x[i]=fmaf(p*r,x.x[i],acc.x[i]*alpha);
    }
    if (t<count) {
        a.inv[start+t]=inv;
        a.weights[start+t]=divide(exponential(score-mx),total);
    }
    float norm=divide(1.f,total);
    #pragma unroll
    for (int i=0; i<36; i+=4) {
        float *dst=a.out+row*D+(i<32 ? (i/8)*512+t*8+i%8 : 2048+t*4);
        __stcs(reinterpret_cast<float4*>(dst),make_float4(acc.x[i]*norm,acc.x[i+1]*norm,
                                                          acc.x[i+2]*norm,acc.x[i+3]*norm));
    }
}

template<int Q, bool BF>
__global__ __launch_bounds__(Threads, Q==1 ? 4 : 2) void residual_backward(Residual a) {
    extern __shared__ uint4 cache[];
    const int states=Q==1 ? 0 : a.history_size();
    if constexpr (Q!=1) a.stage(cache,states);
    // At most 32 dot products per tile, one per lane of the finishing warp.
    constexpr int Tile=Q==1 ? 16 : 4;
    __shared__ float dots[Tile][2*Q][Warps];
    __shared__ float coeff[16][2*Q+1];
    const int t=threadIdx.x, lane=t%32, col=t*8, count=a.blocks_n+1;
    const I token=blockIdx.x, start=token*count;
    Vec<8> g[Q];
    Query<BF> query[Q];
    #pragma unroll
    for (int q=0; q<Q; ++q) {
        g[q]=load<8>(a.grad,(token*Q+q)*D+col,false);
        query[q].read(a.query,q*D+col);
    }
    if constexpr (Q!=1) asm volatile("cp.async.wait_group 0;" ::: "memory");
    for (int first=0; first<count; first+=Tile) {
        if (first) __syncthreads();
        int stop=min(count,first+Tile);
        for (int m=first; m<stop; ++m) {
            auto x=a.state(m,col,cache,states);
            #pragma unroll
            for (int q=0; q<Q; ++q) {
                float xg=warp_sum(dot8(x,g[q])), xq=warp_sum(dot8(x,query[q].get()));
                if (!lane) {
                    dots[m-first][2*q][t/32]=xg;
                    dots[m-first][2*q+1][t/32]=xq;
                }
            }
        }
        __syncthreads();
        int m=t/(2*Q), j=t%(2*Q);
        if (first+m<stop) coeff[first+m][j]=finish9(dots[m][j]);
    }
    if (t<32) {
        __syncwarp();
        float r=lane<count ? __ldg(a.inv+start+lane) : 0.f, alpha=0.f;
        #pragma unroll
        for (int q=0; q<Q; ++q) {
            float w=lane<count ? __ldg(a.weights+(start+lane)*Q+q) : 0.f;
            float dw=lane<count ? r*coeff[lane][2*q] : 0.f;
            float s=__fmul_rn(w,dw);
            #pragma unroll
            for (int i=8; i; i/=2) s+=__shfl_xor_sync(~0u,s,i);
            if (lane<count) {
                float da=w*(dw-s);
                alpha=fmaf(da,(ScoreScale*r)*coeff[lane][2*q+1],fmaf(w,dw,alpha));
                coeff[lane][2*q]=r*w;
                coeff[lane][2*q+1]=(ScoreScale*r)*da;
            }
        }
        if (lane<count) coeff[lane][2*Q]=divide(r*r,D)*alpha;
    }
    __syncthreads();
    const int n=a.blocks_n-(a.last!=nullptr);
    for (int m=a.db ? 0 : (a.dl ? n : a.blocks_n); m<count-(!a.dp); ++m) {
        auto x=a.state(m,col,cache,states);
        Vec<8> dx={};
        #pragma unroll
        for (int q=0; q<Q; ++q) {
            auto v=query[q].get();
            float wg=coeff[m][2*q], wq=coeff[m][2*q+1];
            #pragma unroll
            for (int i=0; i<8; ++i) dx.v[i]=fmaf(wq,v.v[i],fmaf(wg,g[q].v[i],dx.v[i]));
        }
        #pragma unroll
        for (int i=0; i<8; ++i) dx.v[i]=fmaf(-coeff[m][2*Q],x.v[i],dx.v[i]);
        if (m==a.blocks_n && a.skip) {
            auto skip=load<8>(a.skip,token*D+col,a.partial_bf);
            #pragma unroll
            for (int i=0; i<8; ++i) dx.v[i]=__fadd_rn(a.partial_bf ? bf(dx.v[i]) : dx.v[i],skip.v[i]);
        }
        if (m<n) store(a.db,(token*n+m)*D+col,dx,a.blocks_bf);
        else if (m==a.blocks_n) store(a.dp,token*D+col,dx,a.partial_bf);
        else store(a.dl,token*D+col,dx,a.blocks_bf);
    }
}
template<int Q, bool BF> void launch(Residual a, int rows, cudaStream_t stream) {
    int bytes=Q==1 ? 0 : a.history_size()*D*sizeof(B);
    if (a.grad) residual_backward<Q,BF><<<rows,Threads,bytes,stream>>>(a);
    else if constexpr (Q!=1) {
        // Short rows already overlap their single global read with the online reduction.
        if (bytes && a.partial_bf && !a.cached && a.blocks_n>=5)
            residual_forward<Q,BF,true><<<rows,Threads,bytes,stream>>>(a);
        else residual_forward<Q,BF><<<rows,Threads,0,stream>>>(a);
    }
}
extern "C" int run_residual(Residual *a, int rows, int q, int bfloat, cudaStream_t stream) {
    if (q==1 && !a->grad) {
        if (!bfloat || !a->blocks_bf) return cudaErrorInvalidValue;
        residual_forward_q1<<<rows,64,0,stream>>>(*a);
        return cudaGetLastError();
    }
    switch (q) {
        case 1: bfloat ? launch<1,true>(*a,rows,stream) : launch<1,false>(*a,rows,stream); break;
        case 3: bfloat ? launch<3,true>(*a,rows,stream) : launch<3,false>(*a,rows,stream); break;
        case 4: bfloat ? launch<4,true>(*a,rows,stream) : launch<4,false>(*a,rows,stream); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
DEV float gate_tanh(float x) {
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
struct Gate {
    const void *h[3], *m[3], *norm[3], *dy[3];
    void *out[3], *dh[3], *dm[3];
    const B *logits, *bias, *dgi;
    B *dfg;
    float *rstd, *c;
    const float *ih, *im, *ch, *cm;
    I hs, ms[3], ds[3];
    int n, shared, bf, norm_bf;
    float eps;
};
static_assert(sizeof(Gate)==328);

template<int V> DEV void store_gate(B *ptr, const Row<4,V>& x) {
    const int t=threadIdx.x;
    #pragma unroll
    for (int i=0; i<16; i+=V) {
        B *dst=ptr+i*128+t*V;
        const float *v=x.x+i;
        unsigned lo=pack_pair(v[0],v[1]), hi=pack_pair(v[2],v[3]);
        if constexpr (V==8)
            __stcs(reinterpret_cast<uint4*>(dst),make_uint4(lo,hi,pack_pair(v[4],v[5]),pack_pair(v[6],v[7])));
        else __stcs(reinterpret_cast<uint2*>(dst),make_uint2(lo,hi));
    }
    __stcs(reinterpret_cast<unsigned*>(ptr+2048+t*2),pack_pair(x.x[16],x.x[17]));
}

// Each branch has its own reduction. Preserve the four-warp reduction tree and
// disable contraction, including in the tanh derivatives, as in the Triton blend.
template<int V, bool Back> __global__ void blend(Gate a) {
    using R = Row<4,V>;
    const int g=blockIdx.x, hg=a.shared ? 0 : g, t=threadIdx.x;
    const I row=blockIdx.y, j=g*I(a.n)+row, base=j*2*D;
    R h(a.h[hg],row*a.hs,a.bf), m(a.m[g],row*a.ms[g],a.bf);
    R f(a.logits,base,true), b(a.logits,base+D,true);
    R w(a.norm[hg],0,Back ? a.norm_bf : V==8), z, dy;
    if (a.bias) {
        R fb(a.bias,g*2*D,true), mb(a.bias,g*2*D+D,true);
        #pragma unroll
        for (int i=0; i<18; ++i) { f.x[i] += fb.x[i]; b.x[i] += mb.x[i]; }
    }
    if constexpr (Back) dy = R(a.dy[g],row*a.ds[g],true);
    float lo=0, hi=0;
    #pragma unroll
    for (int i=0; i<18; ++i) {
        f.x[i]=gate_tanh(f.x[i]); b.x[i]=gate_tanh(b.x[i]);
        z.x[i]=__fmul_rn(1-f.x[i],h.x[i])+__fmul_rn(b.x[i],m.x[i]);
        if constexpr (Back) dy.x[i]=__fmul_rn(dy.x[i],w.x[i]);
        float term = __fmul_rn(z.x[i],Back ? dy.x[i] : z.x[i]);
        if (i<16) lo += term;
        else hi += term;
    }
    __shared__ float sums[8];
    lo = warp_sum(lo); hi = warp_sum(hi);
    if (!(t%32)) { sums[t/32] = lo; sums[4+t/32] = hi; }
    __syncthreads();
    float sum=finish(sums);
    if constexpr (Back) {
        float r=__ldg(a.rstd+j), c=sum*divide(r*r,D);
        if (!t) a.c[j]=c;
        #pragma unroll
        for (int i=0; i<18; ++i) {
            float dz=(dy.x[i]-__fmul_rn(z.x[i],c))*r;
            f.x[i]=-dz*h.x[i]*(1-__fmul_rn(f.x[i],f.x[i]));
            b.x[i]= dz*m.x[i]*(1-__fmul_rn(b.x[i],b.x[i]));
        }
        store_gate(a.dfg+base,f);
        store_gate(a.dfg+base+D,b);
    } else {
        float r=rsqrtf(divide(sum,D)+a.eps);
        if (!t && a.rstd) a.rstd[j]=r;
        #pragma unroll
        for (int i=0; i<18; ++i) z.x[i]=z.x[i]*r*w.x[i];
        store_gate(static_cast<B*>(a.out[g])+row*D,z);
    }
}

// dgi is produced by two dependent GEMMs after dfg. Recompute the blend here
// instead of writing two more width-sized FP32 intermediates to global memory.
template<int Branches> __global__ void gate_final(Gate a) {
    const I row=blockIdx.x, col=threadIdx.x*8, offset=row*D+col;
    const int hg=blockIdx.y;
    auto h=load<8>(a.h[hg],row*a.hs+col,a.bf);
    auto w=load<8>(a.norm[hg],col,a.norm_bf);
    float ih=__ldg(a.ih+hg*I(a.n)+row);
    Vec<8> dh={};
    #pragma unroll 1
    for (int g=hg; g<hg+Branches; ++g) {
        I j=g*I(a.n)+row, base=j*2*D+col;
        auto m=load<8>(a.m[g],row*a.ms[g]+col,a.bf);
        auto f=load<8>(a.logits,base,true), b=load<8>(a.logits,base+D,true);
        auto dy=load<8>(a.dy[g],row*a.ds[g]+col,true);
        auto gh=load<8>(a.dgi,base,true), gm=load<8>(a.dgi,base+D,true);
        float im=__ldg(a.im+j), ch=ih*__ldg(a.ch+j), cm=im*__ldg(a.cm+j), r=__ldg(a.rstd+j), c=__ldg(a.c+j);
        if (a.bias) {
            auto fb=load<8>(a.bias,g*2*D+col,true), mb=load<8>(a.bias,g*2*D+D+col,true);
            #pragma unroll
            for (int i=0; i<8; ++i) { f.v[i]+=fb.v[i]; b.v[i]+=mb.v[i]; }
        }
        Vec<8> dm;
        #pragma unroll
        for (int i=0; i<8; ++i) {
            float ft=1-gate_tanh(f.v[i]), mt=gate_tanh(b.v[i]);
            float z=__fmul_rn(ft,h.v[i])+__fmul_rn(mt,m.v[i]);
            float dz=(__fmul_rn(dy.v[i],w.v[i])-__fmul_rn(z,c))*r;
            dh.v[i]+=__fmul_rn(dz,ft)+__fmul_rn(ih,gh.v[i]-__fmul_rn(h.v[i],ch));
            dm.v[i]=__fmul_rn(dz,mt)+__fmul_rn(im,gm.v[i]-__fmul_rn(m.v[i],cm));
        }
        store(a.dm[g],offset,dm,a.bf);
    }
    store(a.dh[hg],offset,dh,a.bf);
}
extern "C" int run_gate(Gate *a, int branches, cudaStream_t stream) {
    dim3 grid(branches,a->n);
    if (a->dgi) {
        if (a->shared) gate_final<3><<<a->n,Threads,0,stream>>>(*a);
        else gate_final<1><<<dim3(a->n,branches),Threads,0,stream>>>(*a);
    } else if (a->dfg) {
        if (a->norm_bf) blend<8,true><<<grid,128,0,stream>>>(*a);
        else blend<4,true><<<grid,128,0,stream>>>(*a);
    } else {
        if (a->norm_bf) blend<8,false><<<grid,128,0,stream>>>(*a);
        else blend<4,false><<<grid,128,0,stream>>>(*a);
    }
    return cudaGetLastError();
}

// Rank-64 projections use the same [branch, D, 64] weight cache as Triton.
// A warp owns 32 output columns. A pair projects either h or m (dual), or
// one of three sets of weights applied to the same h (shared).
struct Down {
    const void *h[3], *m[3];
    const B *wh, *wm, *bias;
    float *ih, *im, *uh, *um;
    B *gh;
    I hs, ms[3];
    int rows, h_bf, m_bf;
    float eps;
};
static_assert(sizeof(Down)==160);
constexpr int Rank=64;
struct Tile32 {
    uint4 v[32][4];
    // Eight 16-byte rows of an ldmatrix must start in eight different bank groups.
    DEV uint4 *at(int row, int col8) { return &v[row][col8^((row>>1)&3)]; }
};
DEV void stage_weight(Tile32 &w, const B *src) {
    int lane=threadIdx.x%32, col8=lane%4;
    #pragma unroll
    for (int i=0; i<32; i+=8) {
        int row=i+lane/4;
        unsigned dst=__cvta_generic_to_shared(w.at(row,col8));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
                     "r"(dst), "l"(src+row*Rank+col8*8) : "memory");
    }
}
template<bool Trans> DEV uint4 matrix(uint4 *ptr) {
    unsigned addr=__cvta_generic_to_shared(ptr);
    uint4 v;
    if constexpr (Trans)
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" :
                     "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr) : "memory");
    else
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" :
                     "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr) : "memory");
    return v;
}
DEV void mma(float4 &c, uint4 a, unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" :
        "+f"(c.x), "+f"(c.y), "+f"(c.z), "+f"(c.w) :
        "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

enum Projection { Dual, SharedH, ThreeM, ThreeMBF };
template<Projection Mode, int Rows, bool Split=false>
__global__ void rms_down(Down a) {
    constexpr bool Shared=Mode==SharedH, Messages=Mode==ThreeM || Mode==ThreeMBF;
    static_assert(!Split || (Shared && Rows==16));
    constexpr int Warps=Split ? 3 : (Shared ? 6 : (Messages ? 2 : 4)), Inputs=Mode==Dual ? 2 : 1;
    __shared__ Tile32 weights[2][Warps], x[2][Inputs];
    __shared__ float inv[Inputs][Rows];
    __shared__ float2 hidden[Mode==Dual ? Rows : 1][Rank/2];
    const int t=threadIdx.x, lane=t%32, warp=t/32, pair=warp/2;
    const int first=blockIdx.x*Rows, group=Split ? warp : (Shared ? pair : int(blockIdx.y));
    const int half_col=32*(Split ? blockIdx.y%2 : warp%2);
    const I base=I(group)*a.rows;
    const bool message=Messages || (Mode==Dual && pair==1);
    const B *w=(message ? a.wm : a.wh)+group*D*Rank+half_col;
    const void *src=message ? a.m[group] : a.h[Shared ? 0 : group];
    const I stride=message ? a.ms[group] : a.hs;
    const bool src_bf=Messages ? Mode==ThreeMBF : (message ? a.m_bf : a.h_bf);
    const int input=Shared ? 0 : pair;
    const int r0=Shared ? t/4 : (t%64)/4;
    constexpr int Loads=Shared ? 1 : Rows/16;
    float sq[Loads]={};
    float4 accum[Rows/16][4]={};
    stage_weight(weights[0][warp],w);
    asm volatile("cp.async.commit_group;" ::: "memory");
    // Pipeline two activation tiles ahead of their MMA. Each bank still reduces
    // the original fp32 values in K order, before the BF16 conversion.
    Vec<8> lookahead[2][Loads]={};
    #pragma unroll
    for (int k=0; k<64; k+=32) {
        #pragma unroll
        for (int i=0; i<Loads; ++i) {
            int row=r0+i*16;
            if (row<Rows && first+row<a.rows)
                lookahead[k/32][i]=load<8>(src,(I(first)+row)*stride+k+(t%4)*8,src_bf);
        }
    }
    #pragma unroll 2
    for (int k=0; k<D; k+=32) {
        int bank=(k/32)&1;
        Tile32 &tile=x[bank][input];
        auto &next=lookahead[bank];
        if (k+32<D) stage_weight(weights[1-bank][warp],w+(k+32)*Rank);
        asm volatile("cp.async.commit_group;" ::: "memory");
        if (r0<Rows) {
            #pragma unroll
            for (int i=0; i<Loads; ++i) {
                int row=r0+i*16;
                sq[i]+=dot8(next[i],next[i]);
                *tile.at(row,t%4)=pack(next[i]);
                if (k+64<D && first+row<a.rows)
                    next[i]=load<8>(src,(I(first)+row)*stride+k+64+(t%4)*8,src_bf);
            }
        }
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();
        #pragma unroll
        for (int kk=0; kk<2; ++kk) {
            uint4 left[Rows/16];
            #pragma unroll
            for (int m=0; m<Rows/16; ++m)
                left[m]=matrix<false>(tile.at(m*16+lane%16,kk*2+lane/16));
            #pragma unroll
            for (int n=0; n<2; ++n) {
                uint4 right=matrix<true>(weights[bank][warp].at(kk*16+lane%16,n*2+lane/16));
                #pragma unroll
                for (int m=0; m<Rows/16; ++m) {
                    mma(accum[m][2*n],left[m],right.x,right.y);
                    mma(accum[m][2*n+1],left[m],right.z,right.w);
                }
            }
        }
        // Only the issuing warp reuses its weight bank. Activation banks alternate across CTA barriers.
        __syncwarp();
    }
    if (r0<Rows) {
        #pragma unroll
        for (int i=0; i<Loads; ++i) {
            int row=r0+16*i;
            float sum=sq[i];
            sum+=__shfl_xor_sync(~0u,sum,2,4);
            sum+=__shfl_xor_sync(~0u,sum,1,4);
            if (!(t%4)) {
                float r=rsqrtf(divide(sum,D)+a.eps);
                inv[input][row]=r;
                float *out=message ? a.im : a.ih;
                if (out && (!Split || !half_col) && first+row<a.rows) out[(Shared ? 0 : base)+first+row]=r;
            }
        }
    }
    __syncthreads();
    #pragma unroll
    for (int m=0; m<Rows/16; ++m) {
        #pragma unroll
        for (int i=0; i<2; ++i) {
            int row=16*m+8*i+lane/4;
            float r=inv[input][row];
            #pragma unroll
            for (int n=0; n<4; ++n) {
                int col=half_col+8*n+2*(lane%4);
                float4 &v=accum[m][n];
                float2 u=make_float2((i ? v.z : v.x)*r,(i ? v.w : v.y)*r);
                if (i) { v.z=u.x; v.w=u.y; } else { v.x=u.x; v.y=u.y; }
                if (Mode==Dual && !message) hidden[row][col/2]=u;
                float *dst=message ? a.um : a.uh;
                if (dst && first+row<a.rows) *reinterpret_cast<float2*>(dst+(base+first+row)*Rank+col)=u;
            }
        }
    }
    if constexpr (!Shared) {
        if constexpr (!Messages) __syncthreads();
        if (message) {
            #pragma unroll
            for (int n=0; n<4; ++n) {
                int col=half_col+8*n+2*(lane%4);
                Vec<2> b={};
                if (a.bias) b=load<2>(a.bias,group*Rank+col,true);
                #pragma unroll
                for (int j=0; j<Rows/8; ++j) {
                    int row=j*8+lane/4;
                    if (first+row<a.rows) {
                        float4 v=accum[j/2][n];
                        I off=(base+first+row)*Rank+col;
                        // Shared-H wrote all three projections on this stream before the messages.
                        float2 h=Messages ? __ldg(reinterpret_cast<const float2*>(a.uh+off)) : hidden[row][col/2];
                        float lo=__fadd_rn(h.x,j%2 ? v.z : v.x);
                        float hi=__fadd_rn(h.y,j%2 ? v.w : v.y);
                        B *dst=a.gh+off;
                        *reinterpret_cast<unsigned*>(dst)=pack_pair(lo+b.v[0],hi+b.v[1]);
                    }
                }
            }
        }
    }
}
template<int Rows> void launch_down(Down a, int branches, cudaStream_t stream) {
    int tiles=(a.rows+Rows-1)/Rows;
    if (branches==3 && !a.h[1]) {
        // Split only the shared input across two 32-column CTAs. ThreeM already
        // has a branch axis, and splitting Dual would duplicate both inputs.
        if (a.rows<=1024) rms_down<SharedH,16,true><<<dim3(tiles,2),96,0,stream>>>(a);
        else rms_down<SharedH,Rows><<<tiles,192,0,stream>>>(a);
        if (a.gh) {
            if (a.m_bf) rms_down<ThreeMBF,Rows><<<dim3(tiles,3),64,0,stream>>>(a);
            else rms_down<ThreeM,Rows><<<dim3(tiles,3),64,0,stream>>>(a);
        }
    } else rms_down<Dual,Rows><<<dim3(tiles,branches),128,0,stream>>>(a);
}
extern "C" int run_down(Down *a, int branches, cudaStream_t stream) {
    if (a->rows<=2048) launch_down<16>(*a,branches,stream);
    else launch_down<32>(*a,branches,stream);
    return cudaGetLastError();
}

struct Conv {
    const void *src, *weight, *bias;
    const unsigned char *restart;
    void *dst;
    const B *y;
    float *scale;
    I batch_stride, row_stride;
    int length, width, restart_stride, weight_bf, bias_bf;
    float gain, param;
    // Short rows need more independent warps to cover memory latency.
    __host__ __device__ int head_steps(int batch) const { return length*batch<=4096 ? 16 : 32; }
};
static_assert(sizeof(Conv)==104);

DEV void load_taps(Conv a, int col, Vec<8> (&w)[4]) {
    #pragma unroll
    for (int j=0; j<4; ++j) {
        auto pair=load<8>(a.weight,col*4+j*8,a.weight_bf);
        #pragma unroll
        for (int k=0; k<8; ++k) w[3-k%4].v[2*j+k/4]=pair.v[k];
    }
}

// One warp streams eight adjacent channels per lane. Reverse time for dx:
// a restart cuts the history before the forward output, after the adjoint.
template<bool Back, int Steps, int W=1>
__global__ __maxnreg__(128) void conv4(Conv a) {
    constexpr int Dir=Back ? -1 : 1;
    int col=blockIdx.x*W*256+threadIdx.x*8;
    int first=blockIdx.y*Steps+(Back ? Steps-1 : 0);
    int batch=blockIdx.z;
    const B *src=static_cast<const B*>(a.src)+batch*a.batch_stride+I(first)*a.row_stride+col;
    B *out=static_cast<B*>(a.dst)+(I(batch)*a.length+first)*a.width+col;
    Vec<8> w[4];
    load_taps(a,col,w);
    const unsigned char *flags=a.restart ? a.restart+batch*I(a.restart_stride)+first : nullptr;
    // Keep the three BF16 vectors packed across steps to leave room for all 32 taps.
    uint4 x1={}, x2={}, x3={};
    if (Back ? first!=a.length-1 : first!=0) {
        #pragma unroll
        for (int i=-3; i<0; ++i) {
            auto x=__ldg(reinterpret_cast<const uint4*>(src+Dir*i*a.row_stride));
            bool cut=flags && __ldg(flags+Dir*i);
            x3=cut ? uint4{} : x2; x2=cut ? uint4{} : x1; x1=Back && cut ? uint4{} : x;
        }
    }
    constexpr int Tile=8;
    static_assert(Steps%Tile==0);
    #pragma unroll 1
    for (int start=0; start<Steps; start+=Tile) {
        uint4 vals[Tile];
        #pragma unroll
        for (int j=0; j<Tile; ++j) vals[j]=__ldg(reinterpret_cast<const uint4*>(src+Dir*(start+j)*a.row_stride));
        #pragma unroll
        for (int j=0; j<Tile; ++j) {
            int i=start+j;
            bool cut=flags && __ldg(flags+Dir*i);
            if (!Back && cut) x1=x2=x3={};
            auto val=vals[j];
            Vec<8> x=unpack(val), y;
            #pragma unroll
            for (int k=0; k<8; ++k) {
                float acc=fmaf(x.v[k],w[0].v[k],Back ? 0.f : x.v[k]);
                acc=fmaf(unpack(x1).v[k],w[1].v[k],acc);
                acc=fmaf(unpack(x2).v[k],w[2].v[k],acc);
                acc=fmaf(unpack(x3).v[k],w[3].v[k],acc);
                y.v[k]=__fmul_rn(Back ? acc+x.v[k] : acc,a.gain);
            }
            store(out,Dir*i*a.width,y,true);
            x3=x2; x2=x1; x1=val;
            if (Back && cut) x1=x2=x3={};
        }
    }
}

// Match Triton's 128-lane butterfly: XOR with 16, 8, 4, 2, 1, 64, 32.
DEV float head_dot(Vec<8> x, Vec<8> y) {
    unsigned mask=0xffffu << (threadIdx.x & 16);
    float p[8];
    #pragma unroll
    for (int i=0; i<8; ++i) {
        float v=__fmul_rn(x.v[i],y.v[i]);
        v+=__shfl_xor_sync(mask,v,2);
        p[i]=v+__shfl_xor_sync(mask,v,1);
    }
    float sum=((p[0]+p[4])+(p[2]+p[6]))+((p[1]+p[5])+(p[3]+p[7]));
    sum+=__shfl_xor_sync(mask,sum,8);
    return sum+__shfl_xor_sync(mask,sum,4);
}
constexpr float ClipEps=1.e-6f;
template<int Norm> DEV Vec<8> norm_grad(Conv a, Vec<8> g, I off) {
    auto y=load<8>(a.y,off,true);
    float s=a.scale[off/128];
    float dot=head_dot(g,y);
    float proj=dot/128.f;
    if constexpr (Norm==1) {
        if (s>=1.f) return g;
        float denom=a.param*(a.param-ClipEps*s);
        proj=denom>0.f ? divide(dot,denom) : 0.f;
    }
    #pragma unroll
    for (int i=0; i<8; ++i) g.v[i]=bf(s*fmaf(-proj,y.v[i],g.v[i]));
    return g;
}

// Each warp streams 256 channels. Reverse time for dx so the same three
// registers carry future derivatives, cutting the history *after* each restart.
template<bool Back, int Norm>
__global__ __launch_bounds__(128,4) void conv4_head(Conv a) {
    constexpr int Direction=Back ? -1 : 1;
    const int steps=a.head_steps(gridDim.y);
    // A partial 1024-channel tile would strand three warps at width 2304.
    const int tiles=a.width/256;
    int linear=blockIdx.x*4+threadIdx.x/32;
    int col=(linear%tiles)*256+(threadIdx.x%32)*8;
    const int batch=blockIdx.y, first=(linear/tiles)*steps;
    if (first>=a.length) return;
    const I row0=I(batch)*a.length;
    Vec<8> w[4];
    load_taps(a,col,w);
    void *__restrict__ dst=a.dst;
    Vec<8> x1={}, x2={}, x3={};
    #pragma unroll 4
    for (int j=-3; j<steps; ++j) {
        int t=first+(Back ? steps-1 : 0)+Direction*j;
        if (unsigned(t)>=unsigned(a.length)) continue;
        I off=(row0+t)*a.width+col;
        bool cut=a.restart && a.restart[I(batch)*a.restart_stride+t];
        auto x=load<8>(a.src,I(batch)*a.batch_stride+t*a.row_stride+col,true);
        if constexpr (Back) x=norm_grad<Norm>(a,x,off);
        if (!Back && cut) { x1={}; x2={}; x3={}; }
        if (j>=0) {
            Vec<8> y;
            #pragma unroll
            for (int i=0; i<8; ++i) {
                float acc=Back ? 0.f : x.v[i];
                acc=fmaf(x.v[i],w[0].v[i],acc);
                acc=fmaf(x1.v[i],w[1].v[i],acc);
                acc=fmaf(x2.v[i],w[2].v[i],acc);
                acc=fmaf(x3.v[i],w[3].v[i],acc);
                y.v[i]=__fmul_rn(Back ? x.v[i]+acc : acc,a.gain);
            }
            if constexpr (!Back) {
                #pragma unroll
                for (int i=0; i<8; ++i) y.v[i]=bf(y.v[i]);
                float sq=head_dot(y,y);
                float s;
                if constexpr (Norm==1) {
                    float root;
                    asm("sqrt.approx.ftz.f32 %0,%1;" : "=f"(root) : "f"(sq));
                    s=fminf(1.f,divide(a.param,root+ClipEps));
                } else s=rsqrtf(sq/128.f+a.param);
                if (!(threadIdx.x%16)) a.scale[off/128]=s;
                #pragma unroll
                for (int i=0; i<8; ++i) y.v[i]*=s;
            }
            store(dst,off,y,true);
        }
        x3=x2; x2=x1; x1=x;
        if (Back && cut) { x1={}; x2={}; x3={}; }
    }
}
template<int Steps, int W=1> void launch_stream(Conv a, int batch, int back, cudaStream_t stream) {
    dim3 grid(a.width/(256*W),a.length/Steps,batch);
    if (back) conv4<true,Steps,W><<<grid,32*W,0,stream>>>(a);
    else conv4<false,Steps,W><<<grid,32*W,0,stream>>>(a);
}
template<int Norm> void launch_conv(Conv a, dim3 grid, int back, cudaStream_t stream) {
    if (back) conv4_head<true,Norm><<<grid,128,0,stream>>>(a);
    else conv4_head<false,Norm><<<grid,128,0,stream>>>(a);
}
extern "C" int run_conv(Conv *a, int batch, int norm, int back, cudaStream_t stream) {
    if (!norm) {
        if (a->width==3072) launch_stream<8,2>(*a,batch,back,stream);
        else if (a->length<=2048) launch_stream<8>(*a,batch,back,stream);
        else launch_stream<32>(*a,batch,back,stream);
        return cudaGetLastError();
    }
    int warps=(a->length/a->head_steps(batch))*(a->width/256);
    dim3 grid((warps+3)/4,batch);
    switch (norm) {
        case 1: launch_conv<1>(*a,grid,back,stream); break;
        case 2: launch_conv<2>(*a,grid,back,stream); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

extern "C" int warm_kernels() {
    cudaFuncAttributes attr;
    for (auto fn : {residual_forward<3,true,true>, residual_forward<4,true,true>,
                    residual_forward<3,false,true>, residual_forward<4,false,true>,
                    residual_backward<3,true>, residual_backward<4,true>,
                    residual_backward<3,false>, residual_backward<4,false>}) {
        cudaError_t err=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,65536);
        if (err!=cudaSuccess) return err;
    }
    #define WARM(...) do { \
        cudaError_t err=cudaFuncGetAttributes(&attr,reinterpret_cast<const void *>(__VA_ARGS__)); \
        if (err!=cudaSuccess) return err; \
    } while (0)
    WARM(residual_forward_q1);
    WARM(residual_forward<3,true>);
    WARM(residual_forward<4,true>);
    WARM(residual_forward<3,false>);
    WARM(residual_forward<4,false>);
    WARM(rms_down<SharedH,16,true>);
    WARM(rms_down<SharedH,16>);
    WARM(rms_down<SharedH,32>);
    WARM(rms_down<Dual,16>);
    WARM(rms_down<Dual,32>);
    WARM(rms_down<ThreeM,16>);
    WARM(rms_down<ThreeM,32>);
    WARM(rms_down<ThreeMBF,16>);
    WARM(rms_down<ThreeMBF,32>);
    WARM(blend<4,true>);
    WARM(blend<4,false>);
    WARM(blend<8,true>);
    WARM(blend<8,false>);
    WARM(gate_final<1>);
    WARM(gate_final<3>);
    WARM(conv4<true,8>);
    WARM(conv4<false,8>);
    WARM(conv4<true,8,2>);
    WARM(conv4<false,8,2>);
    WARM(conv4<true,32>);
    WARM(conv4<false,32>);
    WARM(conv4_head<true,1>);
    WARM(conv4_head<false,1>);
    WARM(conv4_head<true,2>);
    WARM(conv4_head<false,2>);
    #undef WARM
    return cudaGetLastError();
}
"""

_lock = threading.Lock()
_modules: dict[int, ctypes.CDLL | None] = {}


def _find_nvcc() -> str | None:
    for cand in (
        shutil.which("nvcc"),
        os.path.join(os.environ.get("CUDA_HOME", "/usr/local/cuda"), "bin", "nvcc"),
        "/usr/local/cuda/bin/nvcc",
    ):
        if cand and os.access(cand, os.X_OK):
            return cand
    return None


def _compile(sm: int) -> ctypes.CDLL | None:
    nvcc = _find_nvcc()
    if not nvcc:
        logger.warning("nvcc unavailable; using Triton for residuals, gates and static convolutions")
        return None
    flags = ["-O3", "-std=c++17", f"-arch=sm_{sm}"]
    digest = hashlib.sha256((" ".join(flags) + "\n" + _SOURCE).encode()).hexdigest()[:16]
    cache_dir = Path(tempfile.gettempdir()) / "halo_sm90_cuda"
    cache_dir.mkdir(parents=True, exist_ok=True)
    so_path = cache_dir / f"halo_res_mg_sm{sm}_{digest}.so"
    if not so_path.is_file():
        cu_path = cache_dir / f"halo_res_mg_sm{sm}_{digest}.{os.getpid()}.cu"
        tmp_so = cache_dir / f"halo_res_mg_sm{sm}_{digest}.{os.getpid()}.so"
        try:
            cu_path.write_text(_SOURCE, encoding="utf-8")
            proc = subprocess.run(
                [nvcc, "-shared", "-Xcompiler", "-fPIC", *flags, str(cu_path), "-o", str(tmp_so)],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                logger.warning("nvcc failed for res_mg sm_%d: %s", sm, (proc.stderr or proc.stdout)[-800:])
                return None
            os.replace(tmp_so, so_path)
        finally:
            cu_path.unlink(missing_ok=True)
            tmp_so.unlink(missing_ok=True)
    mod = ctypes.CDLL(str(so_path))
    for fn, args, scalars in (
        (mod.run_residual, _Residual, 3),
        (mod.run_gate, _Gate, 1),
        (mod.run_down, _Down, 1),
        (mod.run_conv, _Conv, 3),
    ):
        fn.argtypes = [ctypes.POINTER(args), *([ctypes.c_int] * scalars), ctypes.c_void_p]
        fn.restype = ctypes.c_int
    mod.warm_kernels.argtypes = []
    mod.warm_kernels.restype = ctypes.c_int
    return mod


def load_kernels(device: torch.device) -> ctypes.CDLL | None:
    """Compile once per architecture in eager warm-up, never on a capture miss."""
    if device.type != "cuda" or torch.version.hip is not None:
        return None
    major, minor = torch.cuda.get_device_capability(device)
    sm = 10 * major + minor
    if sm not in (86, 90):
        return None
    if sm not in _modules:
        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing():
                return None
        with _lock:
            if sm not in _modules:
                _modules[sm] = _compile(sm)
    return _modules[sm]


def warm_kernels(device: torch.device) -> None:
    """Load CUDA functions that small warm-up tensors do not launch."""
    mod = load_kernels(device)
    if mod is not None:
        with torch.cuda.device(device):
            if not torch.cuda.is_current_stream_capturing():
                torch.cuda.check_error(mod.warm_kernels())


class _Residual(ctypes.Structure):
    _fields_ = [
        (name, ctypes.c_void_p) for name in "blocks partial query last out weights inv cached grad db dp dl skip".split()
    ] + [
        ("stride", ctypes.c_int64), ("step", ctypes.c_int64), ("blocks_n", ctypes.c_int),
        ("partial_bf", ctypes.c_int), ("blocks_bf", ctypes.c_int), ("eps", ctypes.c_float),
    ]


def _ptr(t: torch.Tensor | None) -> int | None:
    return None if t is None else t.data_ptr()


def _dense(t, device, dtype, numel) -> bool:
    return (
        t.device == device and t.dtype == dtype and t.numel() == numel and t.is_contiguous() and t.data_ptr() % 16 == 0
    )


def try_residual(
    blocks, partial, query, last, out, weights, inv, eps, cached=None, grad=None, db=None, dp=None, dl=None, skip=None
) -> bool:
    rows, count, q = weights.shape
    # Both two-warp forwards are bandwidth-bound; keep Triton until CUDA clears the dispatch margin.
    if q == 1 and grad is None:
        return False
    if (
        partial.shape[-1] != _WIDTH or not 0 < rows <= 2**31 - 1 or count > 16 or q not in (1, 3, 4)
        or blocks.dtype not in (torch.bfloat16, torch.float32) or query.dtype not in (torch.bfloat16, torch.float32)
        or partial.dtype not in (torch.bfloat16, torch.float32)
        or (skip is not None and (skip.dtype != partial.dtype or not skip.is_contiguous()))
        or (grad is not None and not _dense(grad, partial.device, torch.float32, rows * q * _WIDTH))
        or blocks.stride(-1) != 1 or blocks.stride(0) % 8 or blocks.stride(1) % 8
        or not partial.is_contiguous() or not query.is_contiguous()
        or (last is not None and (last.dtype != blocks.dtype or not last.is_contiguous()))
        or (grad is not None and last is not None and (db is None) != (dl is None))
        or any(t is not None and (t.device != partial.device or t.data_ptr() % 16)
               for t in (blocks, partial, query, last, grad, skip))
    ):
        return False
    mod = load_kernels(partial.device)
    if mod is None:
        return False
    args = _Residual(
        *map(_ptr, (blocks, partial, query, last, out, weights, inv, cached, grad, db, dp, dl, skip)),
        blocks.stride(0), blocks.stride(1), count - 1, partial.dtype == torch.bfloat16, blocks.dtype == torch.bfloat16, eps,
    )
    with torch.cuda.device(partial.device):
        err = mod.run_residual(ctypes.byref(args), rows, q, query.dtype == torch.bfloat16,
                               ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
        torch.cuda.check_error(err)
    return True


class _Gate(ctypes.Structure):
    _fields_ = [(name, ctypes.c_void_p * 3) for name in "h m norm dy out dh dm".split()] + [
        (name, ctypes.c_void_p) for name in "logits bias dgi dfg rstd c ih im ch cm".split()
    ] + [
        ("hs", ctypes.c_int64), ("ms", ctypes.c_int64 * 3), ("ds", ctypes.c_int64 * 3), ("n", ctypes.c_int),
        ("shared", ctypes.c_int), ("bf", ctypes.c_int), ("norm_bf", ctypes.c_int), ("eps", ctypes.c_float),
    ]


def try_gate(
    states, messages, norms, logits, bias, rstd, *, eps=0.0, out=(), dy=(), dfg=None, c=None,
    dgi=None, ih=None, im=None, ch=None, cm=None, dh=(), dm=(),
) -> bool:
    h = states[0]
    if h.shape[-1] != _WIDTH or not 1024 * _WIDTH <= h.numel() <= 65535 * _WIDTH:
        return False
    if (
        h.dtype not in (torch.bfloat16, torch.float32)
        or any(t.dtype != h.dtype or t.shape != h.shape or t.stride(-1) != 1 for t in (*states, *messages))
        or any(not _dense(t, h.device, torch.bfloat16, h.numel()) for t in out)
        or any(t.dtype != torch.bfloat16 or t.device != h.device or t.data_ptr() % 16
               or t.shape != (h.numel() // _WIDTH, _WIDTH) or t.stride(1) != 1 or t.stride(0) % 8 for t in dy)
        or not _dense(logits, h.device, torch.bfloat16, len(messages) * 2 * h.numel())
        or any(not _dense(t, h.device, norms[0].dtype, _WIDTH) for t in norms)
        or norms[0].dtype not in (torch.bfloat16,torch.float32)
        or any(t.device != h.device or t.data_ptr() % 16 for t in (*states, *messages))
    ):
        return False
    hs = h.stride(-2) if h.ndim>1 else _WIDTH
    ms = tuple(t.stride(-2) if t.ndim>1 else _WIDTH for t in messages)
    if hs%8 or any(s%8 for s in ms) or any(t.stride()!=h.stride() for t in states):
        return False
    mod = load_kernels(h.device)
    if mod is None:
        return False
    args = _Gate(
        *(tuple(map(_ptr,group)) for group in (states,messages,norms,dy,out,dh,dm)),
        *map(_ptr,(logits,bias,dgi,dfg,rstd,c,ih,im,ch,cm)),
        hs, ms, tuple(t.stride(0) for t in dy), h.numel()//_WIDTH, len(states)<len(messages), h.dtype==torch.bfloat16,
        norms[0].dtype==torch.bfloat16, eps,
    )
    with torch.cuda.device(h.device):
        err = mod.run_gate(ctypes.byref(args), len(messages), ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
        torch.cuda.check_error(err)
    return True


class _Down(ctypes.Structure):
    _fields_ = [(name, ctypes.c_void_p * 3) for name in ("h", "m")] + [
        (name, ctypes.c_void_p) for name in "wh wm bias ih im uh um gh".split()
    ] + [
        ("hs", ctypes.c_int64), ("ms", ctypes.c_int64 * 3), ("rows", ctypes.c_int),
        ("h_bf", ctypes.c_int), ("m_bf", ctypes.c_int), ("eps", ctypes.c_float),
    ]


def try_down(states, wh, eps, ih, uh, *, messages=(), wm=None, bias=None, im=None, um=None, gh=None) -> bool:
    """Project one or three pairs, reusing a single hidden state for shared QKV gates."""
    h = states[0]
    branches = len(messages) or 3
    rows = h.numel() // _WIDTH
    if (
        not h.is_cuda or h.shape[-1] != _WIDTH or not 0 < rows <= 2**31 - 32
        or branches not in (1, 3) or len(states) not in (1, branches) or wh is None
        or (len(states) < branches and uh is None)
        or (not messages and (len(states) != 1 or gh is not None))
        or (messages and (wm is None or gh is None))
    ):
        return False
    # On Ampere, Triton is faster on BF16 messages; still project shared H natively.
    if (
        len(states) == 1 and len(messages) == 3 and messages[0].dtype == torch.bfloat16
        and torch.cuda.get_device_capability(h.device) == (8, 6)
    ):
        return False
    for group in (states, messages):
        if any(t.shape != h.shape or t.dtype != group[0].dtype
               or t.dtype not in (torch.float32, torch.bfloat16) or t.device != h.device
               or t.stride(-1) != 1 or t.data_ptr() % 16 for t in group):
            return False
    hs = h.stride(-2) if h.ndim > 1 else _WIDTH
    ms = tuple(t.stride(-2) if t.ndim > 1 else _WIDTH for t in messages)
    if hs % 8 or any(s % 8 for s in ms) or any(t.stride() != h.stride() for t in states):
        return False
    for tensor, dtype, size in (
        (wh, torch.bfloat16, branches * _WIDTH * 64),
        (wm, torch.bfloat16, branches * _WIDTH * 64),
        (bias, torch.bfloat16, branches * 64),
        (gh, torch.bfloat16, branches * rows * 64),
        (ih, torch.float32, len(states) * rows),
        (im, torch.float32, branches * rows),
        (uh, torch.float32, branches * rows * 64),
        (um, torch.float32, branches * rows * 64),
    ):
        if tensor is not None and not _dense(tensor, h.device, dtype, size):
            return False
    mod = load_kernels(h.device)
    if mod is None:
        return False
    args = _Down(
        tuple(map(_ptr, states)), tuple(map(_ptr, messages)), *map(_ptr, (wh, wm, bias, ih, im, uh, um, gh)),
        hs, ms, rows, h.dtype == torch.bfloat16, bool(messages) and messages[0].dtype == torch.bfloat16, eps,
    )
    with torch.cuda.device(h.device):
        err = mod.run_down(ctypes.byref(args), branches, ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
        torch.cuda.check_error(err)
    return True


class _Conv(ctypes.Structure):
    _fields_ = [(name, ctypes.c_void_p) for name in "src weight bias restart dst y scale".split()] + [
        ("batch_stride", ctypes.c_int64), ("row_stride", ctypes.c_int64),
    ] + [(name, ctypes.c_int) for name in (
        "length width restart_stride weight_bf bias_bf".split()
    )] + [("gain", ctypes.c_float), ("param", ctypes.c_float)]


def try_conv4(
    src, weight, restarts, restart_stride, dst, gain, *, bias=None, residual=None, back=False,
    norm_mode=None, param=0.0, y=None, scale=None,
) -> bool:
    """Launch the streaming K=4 convolution or its adjoint on aligned BSH or BSHD row slices."""
    batch, length = src.shape[:2]
    width = weight.shape[0]
    norm = {None: 0, "l2_clip": 1, "rms_norm": 2}[norm_mode]
    if residual is not None or bias is not None or src.dtype != torch.bfloat16 or dst.dtype != torch.bfloat16:
        return False
    if (
        width not in (1024, 2304, 3072) or src.stride(1) not in (width, 8192)
        or length not in (1024, 2048, 4096, 8192, 16384)
        or (batch != 1 and (batch, length) not in ((16, 1024), (8, 2048), (5, 4096), (2, 8192)))
    ):
        return False
    rows = batch * length
    if not norm:
        # Small grids need more warps. Large dense grids already saturate memory in Triton.
        short = length == 1024 and (width != 3072 or src.stride(1) == width)
        narrow = width == 1024 and (length == 2048 or (length == 8192 and src.stride(1) == 8192))
        if batch != 1 or not (short or narrow):
            return False
    elif (
        rows * width < 4096 * 1024
        or (back and (width == 3072 or (width == 2304 and rows > 4096)))
        # Without restart checks Triton closes the gap on the longest adjoints and wide RMS heads.
        or (restarts is None and ((back and rows > 8192) or (norm_mode == "rms_norm" and width == 3072 and rows == 4096)))
    ):
        return False
    tensors = (src, weight, dst, y)
    if (
        not src.is_cuda or weight.numel() != width * 4
        or src.numel() != batch * length * width or dst.numel() != src.numel()
        or src.stride(-1) != 1 or src.stride(0) % 8 or src.stride(1) % 8
        or (src.ndim == 4 and src.stride(2) != src.shape[-1])
        or any(t is not None and (t.dtype not in (torch.bfloat16, torch.float32)
                                  or t.device != src.device or t.data_ptr() % 16) for t in tensors)
        or any(t is not None and not t.is_contiguous() for t in tensors[1:])
        or (restarts is not None and (restarts.device != src.device or restarts.dtype != torch.uint8
                                      or not restarts.is_contiguous() or restart_stride not in (0, length)
                                      or restarts.numel() < (batch - 1) * restart_stride + length))
    ):
        return False
    if norm and (
        scale is None
        or not _dense(scale, src.device, torch.float32, src.numel() // 128)
        or (back and (y is None or y.dtype != torch.bfloat16 or y.numel() != src.numel()))
    ):
        return False
    mod = load_kernels(src.device)
    if mod is None:
        return False
    args = _Conv(
        *map(_ptr, (src, weight, bias, restarts, dst, y, scale)), src.stride(0), src.stride(1),
        length, width, restart_stride, weight.dtype == torch.bfloat16,
        bias is not None and bias.dtype == torch.bfloat16, gain, param,
    )
    with torch.cuda.device(src.device):
        err = mod.run_conv(ctypes.byref(args), batch, norm, back, ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
        torch.cuda.check_error(err)
    return True
