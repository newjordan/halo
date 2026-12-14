# Submission

## Track

- Track: `ft-inkling`
- Model: `thinkingmachines/Inkling-2-Mini`
- Best-use tracks: `modal`
- Team lead: `@newjordan`
- Branch of the public fork that holds the final code: `ft-inkling`

## What changed and why

We post-trained `thinkingmachines/Inkling-2-Mini` (`fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`) inside Halo (`hopper-1.3.0`) using Halo's native hybrid attention + grouped-expert MoE LoRA (`r=32`, `alpha=64`, `812,285,952` trainable parameters across 24 layers × 128 experts plus 6 attention projections) to forge **Bodkin (`v89`)** for strict native tool calling inside the `angelX` coding harness and generative visual-craft workflows. Unadapted Inkling-2-Mini frequently routes structured file/edit/search requests to `shell` or wrong tools (`13/48` tool/wire errors) and burns thinking tokens on `48/48` turns under low-effort budgets; hybrid MoE + attention SFT eliminates tool/wire routing errors (`0/48`) and unnecessary thinking loops (`0/48`) while raising strict end-to-end tool-call accuracy from `60.4%` to `87.5%`.

## Result

- Metric: strict native tool-call pass rate (exact declared tool name, exact typed JSON arguments, valid final-channel wire syntax)
- Unit: fraction of 48 responses (`16` zero-overlap held-out tasks × `3` seeds: `1701`, `1702`, `1703`)
- Conditions: `thinkingmachines/Inkling-2-Mini` (`fcd43a42`), identical PyTorch BF16 inference path (`ft_inkling/restore.py` 384-tensor fold), training seed `8902`, eval seeds `[1701, 1702, 1703]`, `temperature=0.2`, `top_p=1.0`, `top_k=0`, `max_new_tokens=192`, `reasoning_effort=low`, `eos_token_id=200006`, `pad_token_id=199999`
- Baseline (unadapted base): `29/48 (60.4%)` (`0.6042`, `854.7s` wall, `97.7` mean tok/task, `13/48` tool/wire errors)
- Fine-tuned (`Bodkin / v89`): `42/48 (87.5%)` (`0.875`, `449.4s` wall = `1.90×` behavioral speedup at identical `5.49 agg tok/s`, `51.4` mean tok/task, `0/48` tool/wire errors)
- Seed 1701: base `0.625` (`10/16`) vs Bodkin `0.875` (`14/16`)
- Seed 1702: base `0.625` (`10/16`) vs Bodkin `0.875` (`14/16`)
- Seed 1703: base `0.5625` (`9/16`) vs Bodkin `0.875` (`14/16`)

## How to reproduce

```bash
# 1. Verify fixture controls & zero train-eval overlap
python -B ft_inkling/eval/judge.py --self-test

# 2. Extract baked.tar.gz from https://huggingface.co/datasets/Frosty40/Inkling-2-Mini-Bodkin-SFT
#    into /tmp/v89_data (or rebuild deterministically with ft_inkling/build_data.py) and train:
python -B -u scripts/training/sft.py ft_inkling/configs/sft.yaml

# 3. Prepare BF16 base and folded Bodkin checkpoint, then score identically across 3 seeds:
python -B ft_inkling/eval/base.py /tmp/base_bf16
python -B ft_inkling/restore.py --merge /tmp/bodkin_bf16
python -B ft_inkling/eval/judge.py --model /tmp/base_bf16
python -B ft_inkling/eval/judge.py --model /tmp/bodkin_bf16
```

Requires 1× NVIDIA H200 (or 128 GB unified-memory GB10) for BF16 evaluation (~8 minutes end-to-end across 3 seeds).

## What it builds on

- Base model: `thinkingmachines/Inkling-2-Mini` (`fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`)
- Trainer & hybrid MoE LoRA runtime: `whitecircle/halo` (`2ffbfc15639dc288163214618e17a2e76d63c1fa`)

## Limits

- The primary 3-seed metric evaluates strict single-turn native tool selection, typed arguments, and wire syntax across 14 declared tools; it does not by itself prove multi-turn agentic mastery.
- The `1.90×` wall-clock eval speedup is behavioral (Bodkin emits `51.4` vs `97.7` mean tokens by dropping `48/48` thinking loops), not faster per-token matrix math.
- On a separate 10-prompt greedy 8,192-token Three.js diorama head-to-head control (5 unseen + 5 burned prompts), `v88` finished under the 8,192-token cap more often (`8/10` vs `5/10`) and yielded `6/10` vs `5/10` clean WebGL renders, but introduced `2/8` JS runtime/syntax bugs and did not beat base visually where both finished cleanly. Both results are reported without cherry-picking.

## Acknowledgment

- Rules read and accepted by: @newjordan, 2026-12-01
