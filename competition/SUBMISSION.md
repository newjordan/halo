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

In `halo/kernels`, we pack frozen-expert routes, cast tokens to FP8 once per unweighted route, fuse SwiGLU/expert pre- and post-passes, and reuse activation gradients for router derivatives. Attention projections fuse `Q+OGate+K+V` (`2304→8192`) and `Q+OGate` (`2304→6144`) into single GEMMs with fused LoRA-A and FP8 backward, and fuse K=4 sliding short convolutions with K/V head L2-clip and RMSNorm at `>=16k` tokens (-2.5 to -3.0 GiB activations). In `halo/models/attention`, Triton computes the learned relative-bias band with fused rank-16 bias/gradient kernels and zero-`pb_rev` backward while FlashAttention-3 handles disjoint earlier keys. A zero-extra-pass analytic FP8 `lm_head` backward (`1 - p_tgt`) with `fast_tanh`/`exp2` softcap CE, deferred AdamW norm reads, block-residual fusions, compact selective checkpointing, and CUDA graphs eliminate remaining memory traffic and sync overhead.

## Result

**2,428.5 → 13,717.1 tokens/s/GPU (5.6484×)** on one NVIDIA H200, `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. The reference kit compared `2ffbfc15` with `cb33c586` using 25 steps, seed 42, one discarded warm-up per side and three interleaved repeats per side. All seven checks passed. The geometric mean uses 9 distinct points where both sides fit. The manifest lists every row label, including duplicate maxima.

| Sequence × batch | Base tok/s | Optimized tok/s | Peak GiB, base / optimized |
|---|---:|---:|---:|
| 1024 × 1 | 1,145.7 | 7,617.5 | 53.6 / 58.5 |
| 1024 × 16 | 2,691.1 | 17,443.3 | 119.2 / 128.4 |
| 2048 × 1 | 2,188.8 | 11,055.2 | 58.0 / 64.2 |
| 2048 × 8 | 2,851.4 | 16,666.8 | 119.2 / 128.4 |
| 4096 × 1 | 2,662.0 | 12,762.9 | 66.7 / 77.3 |
| 4096 × 5 | 2,886.7 | 15,760.5 | 136.6 / 133.7 |
| 8192 × 1 | 2,729.8 | 14,616.4 | 84.2 / 103.3 |
| 8192 × 2 | 2,799.1 | 15,750.3 | 119.2 / 128.4 |
| 16384 × 1 | 2,600.0 | 15,165.7 | 119.2 / 128.4 |
| 32768 × 1 | OOM | 12,842.8 | OOM / 129.4 |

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
