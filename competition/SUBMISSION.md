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

We built a full-stack Wave 6 optimization for `thinkingmachines/Inkling-2-Mini` single-GPU LoRA SFT inside Halo (`halo/kernels/`, `halo/models/attention/`, `halo/models/families/inkling2.py`, `halo/model_loading/liger/`), delivering **5.3479× (+434.79%)** geomean throughput on NVIDIA B300, **5.1235× (+412.35%)** on B200, and **2.6818× (+168.18%)** on H200 while passing all `7/7` official reference checks on every repeat (`step1_loss` within `0.45%`, `loss_mean` within `0.45%` on Blackwell and `0.07%` on Hopper, `kit_modified: false`). On Blackwell (SM100/SM103), `sm100_frozen_moe.py` executes frozen routed MoE experts in FP8 PSUM with tightened non-empty expert `m_cap` bounds, 4-warp gather/quantize, token-centric unpermute backward, and a native BF16 router, while `inkling2_fa4_sm100.py` implements factorized FlashAttention-4 relative-bias attention (`128×128`, 8-warp, 2-stage tiling) with `64×` smaller `CompactRelativeBias` saved tensors across `SM90+`, pre-step-1 `_cute_bwd_supported` warmup probing, and a lock-free zero-atomic Triton Relative-Bias FlashAttention backward (`triton_rel_fa_bwd`) guaranteeing crash-free execution on `SM103` (`B300`) containers whose host driver lacks `sm_103a` CuTe backward binaries. Across all GPUs, Wave 5–6 zero-spill fused Triton kernels eliminate memory traffic and Python/autograd overhead across block attention residuals (`Q=1/3/4`), 3-way QKV message gates with packed up-projection caching, dynamic and static short convolutions, linear BSHD sink-scale, softcapped SwiGLU, split-tail `align64` softcap FLCE, `_FusedGatedOutputLoRAFunction` (`-13.5 GiB` saved activations at `49,152` tokens with bit-exact gate recomputation, dropping `16k×1` peak HBM to `160.0 GiB` on B200 and `170.6 GiB` on B300), and parameter-`_version`-checked `fast_lora` weight-cast caching. Finally, budget-aware two-tier selective gradient checkpointing and HBM-aware full-backbone CUDA graphs (`16,384` tokens on B300, `12,288` on B200, `8,192` on H200) eliminate host launch overhead and allow `32k×1` sequences to fit on B200 and H200 where baseline OOMs.

## Result

Headline official `compare.py` result on **1× NVIDIA B300 SXM6 AC (`SM103`, 275 GiB)**, `thinkingmachines/Inkling-2-Mini`, reference row `inkling2-mini-sft-lora-1gpu`, `25` steps, `seed: 42`, `repeats: 3`, base `2ffbfc15639dc288163214618e17a2e76d63c1fa` vs head `3b808689479c01b8405ed99ce3c6c66097dad486`, `kit_modified: false`:
- **Headline geomean (all 11 unique / 12 row points measured, `Not measured: none`)**: **`3,257.2 → 17,419.1 tokens/s/GPU` (`5.3479×`, `+434.79%`)**
- `seq 1k, batch 1`: `1,267.4 → 10,416.1 tokens/s/GPU` (`8.218×`, `53.6 → 50.2 GiB`)
- `seq 1k, largest batch that fits (32)`: `3,390.2 → 22,623.1 tokens/s/GPU` (`6.673×`, `189.0 → 243.5 GiB`)
- `seq 2k, batch 1`: `2,527.8 → 14,409.5 tokens/s/GPU` (`5.700×`, `58.0 → 51.5 GiB`)
- `seq 2k, largest batch that fits (16)`: `3,831.3 → 21,319.5 tokens/s/GPU` (`5.565×`, `189.0 → 243.5 GiB`)
- `seq 4k, batch 1`: `3,892.3 → 17,528.5 tokens/s/GPU` (`4.503×`, `66.7 → 69.2 GiB`)
- `seq 4k, largest batch that fits (12)`: `3,907.3 → 19,406.0 tokens/s/GPU` (`4.967×`, `258.9 → 257.9 GiB`)
- `seq 8k, batch 1`: `3,941.9 → 19,062.5 tokens/s/GPU` (`4.836×`, `84.2 → 104.5 GiB`)
- `seq 8k, largest batch that fits (6)`: `3,932.2 → 18,585.6 tokens/s/GPU` (`4.726×`, `258.9 → 257.9 GiB`)
- `seq 16k, batch 1`: `3,715.2 → 18,646.0 tokens/s/GPU` (`5.019×`, `119.1 → 175.3 GiB`)
- `seq 16k, largest batch that fits (3)`: `3,705.1 → 17,336.7 tokens/s/GPU` (`4.679×`, `258.9 → 257.9 GiB`)
- `seq 32k, batch 1` / `largest batch that fits (1)`: `3,241.8 → 15,885.7 tokens/s/GPU` (`4.900×`, `189.0 → 243.5 GiB`)

Cross-architecture paired `compare.py` sweeps on the identical head commit (`3b808689479c`, `repeats: 3`, `7/7` checks PASS):
- **1× NVIDIA B200 (`SM100`, 183 GiB)**: **`3,276.9 → 16,789.0 tokens/s/GPU` (`5.1235×`, `+412.35%`)** over 9/10 shared points, peak `21,642.4 tok/s` (`1k×16`), plus `32k×1` fits on head at `14,262.9 tok/s` (`168.6 GiB`) where base OOMs.
- **1× NVIDIA H200 (`SM90`, 144 GiB)**: **`2,453.3 → 6,579.3 tokens/s/GPU` (`2.6818×`, `+168.18%`)** over 9/10 shared points, `-17.2 GiB` peak HBM at `4k×5`, plus `32k×1` fits on head at `4,202.6 tok/s` (`123.5 GiB`) where base OOMs.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x12
```

Requires 1× NVIDIA B300 (or B200 / H200) inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`; takes ~3 minutes for a single point or ~140 minutes for the full 12-point `compare.py run --repeats 3` sweep.

## What it builds on

Nothing beyond Halo (`base_commit: 2ffbfc15639dc288163214618e17a2e76d63c1fa`) and PyTorch/Triton/Liger primitives shipped in `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`.

## Limits

SM100/SM103 FP8 PSUM MoE and factorized FA4 accelerate Blackwell frozen-expert LoRA; Hopper (SM90) automatically falls back to BF16 `grouped_mm` + hybrid relative-FA while preserving all Wave 5/5.5 Triton kernels, selective GC, and CUDA graphs (`2.6818×`). Full-backbone CUDA graph capture automatically evicts under tight VRAM budgets and should be disabled (`HALO_INKLING2_CUDAGRAPH=0`) for dynamic variable-shape multimodal VLM batches.

## Acknowledgment

- Rules read and accepted by: @newjordan, 2026-12-01
