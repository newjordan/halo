# Submission

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-mini-sft-lora-1gpu
- Best-use tracks: nebius
- Team lead: @newjordan
- Branch of the public fork that holds the final code: opt-inkling

## What changed and why

In `halo/kernels`, frozen experts execute via custom persistent Hopper SM90a TMA grouped FP8 GEMMs (`BM=64/128`, `BN=128/256`, `BK=128`, 4-stage TMA pipelines, `evict_first` L2-clean output stores, and CUTLASS-exact epilogue rounding) paired with 9-full-warp `uint4` (`STG.E.128`) native CUDA kernels for route-independent FP8 token casting, fused softcapped SwiGLU forward/backward with compact FP8 intermediate saves, adjoint router-weight derivatives, and vectorized top-k reductions. Attention projections fuse `Q+OGate+K+V` (`2304→8192`) and `Q+OGate` (`2304→6144`) into single GEMMs with cached packed LoRA-A views, FP8 backward, swizzled L2-clip, pitched RMSNorm, and streaming K=4 short convolutions fused with K/V head norm at `>=16k` tokens. In `halo/models/attention`, zero-spill (`STACK:0 LOCAL:0`) Hopper `HGMMA`/`UTMALDG` Triton kernels compute the learned relative-bias band with GQA L2-swizzled tiles, edge-only masking, fused rank-16 bias/gradient projections, and zero-`pb_rev` backward while FlashAttention-3 handles disjoint far-past keys (with native E4M3 forward at `>=8k`). Native SM90a CUDA kernels stage BF16 residual histories in dynamic shared memory via `cp.async` across both forward and backward passes and pipeline rank-64 message-gate projections while keeping large GEMMs on cuBLAS. A zero-extra-pass analytic FP8 `lm_head` backward (`1 - p_tgt`) with L2-hot reverse Pass 2 softcap CE, frozen-parameter CUDA graph edge filtering, deferred AdamW norm reads, and compact selective checkpointing complete the stack.

## Result

**2,477.9 → 18,167.6 tokens/s/GPU (7.3319×)** on one NVIDIA H200, `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. The reference kit compared `2ffbfc15` with `72fbe4bb` using 25 steps, seed 42, one discarded warm-up per side and three interleaved repeats per side. All seven checks passed. The geometric mean uses 9 distinct points where both sides fit. The manifest lists every row label, including duplicate maxima.

| Sequence × batch | Base tok/s | Optimized tok/s | Peak GiB, base / optimized |
|---|---:|---:|---:|
| 1024 × 1 | 1,252.7 | 10,028.4 | 53.6 / 57.8 |
| 1024 × 16 | 2,708.8 | 23,030.0 | 119.2 / 131.1 |
| 2048 × 1 | 2,303.6 | 14,302.8 | 58.0 / 64.3 |
| 2048 × 8 | 2,873.8 | 21,866.9 | 119.2 / 131.1 |
| 4096 × 1 | 2,674.6 | 18,034.2 | 66.7 / 77.3 |
| 4096 × 5 | 2,900.7 | 20,858.1 | 136.6 / 129.7 |
| 8192 × 1 | 2,741.9 | 19,710.7 | 84.2 / 103.4 |
| 8192 × 2 | 2,817.5 | 20,515.9 | 119.2 / 131.1 |
| 16384 × 1 | 2,615.6 | 19,623.8 | 119.2 / 131.1 |
| 32768 × 1 | OOM | 15,352.6 | OOM / 131.8 |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x5
```

Allow about 4 minutes on one H200 per checkout for this point. For the full comparison run `python scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu --base 2ffbfc15639dc288163214618e17a2e76d63c1fa --repeats 3`. See `competition/artifacts/h200_result.json` for the full run.

## What it builds on

Nothing beyond Halo (`base_commit: 2ffbfc15639dc288163214618e17a2e76d63c1fa`) and PyTorch/Triton/Liger primitives shipped in the official Halo container images.

## Limits

SM90 ragged `scaled_fp8` frozen-expert MoE and SM100/SM103 DeepGEMM FP8 PSUM MoE target frozen-expert LoRA; full-parameter MoE expert fine-tuning falls back to BF16 grouped GEMMs while retaining all fused attention, residual, short-conv, softcap FLCE, and selective GC kernels. Full-backbone CUDA graphs evict automatically under tight VRAM pressure and are disabled via `HALO_INKLING2_CUDAGRAPH=0` for variable-shape multimodal VLM runs.

## Acknowledgment

- Rules read and accepted by: @newjordan, 2026-12-01
