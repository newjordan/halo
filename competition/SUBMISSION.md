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

We built a full-stack Wave 7.5 optimization for `thinkingmachines/Inkling-2-Mini` single-GPU LoRA SFT in Halo (`halo/kernels/`, `halo/models/attention/`, `halo/models/families/inkling2.py`, `halo/model_loading/liger/`), delivering **3.7062× (+270.62%)** geomean throughput (`2,438.4 → 9,037.2 tokens/s/GPU`) on NVIDIA H200 (`SM90`), alongside prior Wave 5.5 cross-architecture verification at **5.3479× (+434.79%)** on B300 (`SM103`) and **5.1235× (+412.35%)** on B200 (`SM100`), passing all `7/7` official reference checks on every repeat (`kit_modified: false`). On Hopper (`SM90`), `sm100_frozen_moe.py` introduces a zero-sync ragged (`ALIGN=1`) `scaled_fp8` frozen-expert MoE engine backed by `torch._scaled_grouped_mm` (1D rowwise FP8 activation scales × 2D col-major FP8 weight scales), BF16 expert weight storage release freeing `~23 GiB` HBM, and 4-warp fused gather/softcapped-SwiGLU rowwise FP8 Triton kernels, while preserving DeepGEMM FP8 PSUM frozen-expert MoE on Blackwell (`SM100/SM103`). In `inkling2_fa4_sm100.py`, Hopper Relative-Bias FlashAttention is tuned for 1-warpgroup WGMMA efficiency (`128×128` 8-warp 2-stage forward and lock-free `64×64` 4-warp backward) with `64×` smaller `CompactRelativeBias` saved tensors and pre-step-1 kernel warmups that beat baseline `time_to_first_step_s` on every point. Across all GPUs, Wave 5–7 zero-spill fused Triton kernels accelerate block attention residuals (`Q=1/3/4`), 3-way QKV message gates, dynamic/static short convolutions, linear BSHD sink-scale, split-tail `align64` softcap FLCE, `FusedGatedOutputLoRA` (`-13.5 GiB` saved activations at `48k` tokens), 3-tier `remat_w2` selective gradient checkpointing (saving 1-byte FP8 MoE intermediates), and HBM-aware full-backbone CUDA graphs (`8,192` tokens on H200, `12,288` on B200, `16,384` on B300).

## Result

Headline official `compare.py` result on **1× NVIDIA H200 (`SM90`)** inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, reference row `inkling2-mini-sft-lora-1gpu`, `25` steps, `seed: 42`, `repeats: 3`, base `2ffbfc15639dc288163214618e17a2e76d63c1fa` vs head `a99a3c3d2269b51ddd955695173ce4af84b70e41`, `kit_modified: false` (`competition/artifacts/h200_result.json`):
- **Headline geomean (9 shared points, all outside noise)**: **`2,438.4 → 9,037.2 tokens/s/GPU` (`3.7062×`, `+270.62%`)**
- `seq 1k, batch 1`: `1,144.2 → 6,409.0 tokens/s/GPU` (`53.6 → 58.2 GiB`)
- `seq 1k, largest batch that fits (16)`: `2,700.7 → 10,081.5 tokens/s/GPU` (`119.2 → 130.5 GiB`)
- `seq 2k, batch 1`: `2,217.9 → 8,539.0 tokens/s/GPU` (`58.0 → 66.7 GiB`)
- `seq 2k, largest batch that fits (8)`: `2,867.7 → 9,579.5 tokens/s/GPU` (`119.2 → 130.5 GiB`)
- `seq 4k, batch 1`: `2,669.9 → 9,138.5 tokens/s/GPU` (`66.7 → 83.8 GiB`)
- `seq 4k, largest batch that fits (5)`: `2,896.6 → 9,495.5 tokens/s/GPU` (`136.6 → 131.0 GiB`)
- `seq 8k, batch 1`: `2,736.4 → 10,267.3 tokens/s/GPU` (`84.2 → 118.0 GiB`)
- `seq 8k, largest batch that fits (2)`: `2,810.5 → 9,396.8 tokens/s/GPU` (`119.2 → 130.5 GiB`)
- `seq 16k, batch 1` / `largest batch that fits (1)`: `2,607.5 → 9,087.4 tokens/s/GPU` (`119.2 → 130.5 GiB`)
- `seq 32k, batch 1` / `largest batch that fits (1)`: does not fit on base; fits on head at `9,256.5 tokens/s/GPU` (`134.9 GiB`)

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x5
```

Runs in ~4 minutes from a clean checkout on 1× NVIDIA H200 inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`batch_digests_sha256` `03c219341a957a6c527b0460b4bf0c78ed574f8b9691764d83fe9efd2f884a53` matches bit-for-bit on base and head).

## What it builds on

Nothing beyond Halo (`base_commit: 2ffbfc15639dc288163214618e17a2e76d63c1fa`) and PyTorch/Triton/Liger primitives shipped in the official Halo container images.

## Limits

SM90 ragged `scaled_fp8` frozen-expert MoE and SM100/SM103 DeepGEMM FP8 PSUM MoE target frozen-expert LoRA; full-parameter MoE expert fine-tuning falls back to BF16 grouped GEMMs while retaining all fused attention, residual, short-conv, softcap FLCE, and selective GC kernels. Full-backbone CUDA graphs evict automatically under tight VRAM pressure and are disabled via `HALO_INKLING2_CUDAGRAPH=0` for variable-shape multimodal VLM runs.

## Acknowledgment

- Rules read and accepted by: @newjordan, 2026-12-01
