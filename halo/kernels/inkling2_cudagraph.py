"""Static-shape CUDA Graph capture for Inkling-2-Mini uncheckpointed training steps.

Default-on on Hopper/Blackwell (SM90+) single-GPU runs (opt-out via ``HALO_INKLING2_CUDAGRAPH=0``): captures the full
text backbone via ``make_graphed_callables`` and evicts prior private pools cleanly whenever the batch shape changes."""

from __future__ import annotations

import gc
import logging
from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn

from halo.env import env_flag, env_int
from halo.kernels.fast_lora import capture_cast_scope

logger = logging.getLogger(__name__)

# Maximum tokens per micro-batch for full-backbone CUDA Graph capture so private graph pools fit cleanly in HBM.
_DEFAULT_MAX_BACKBONE_GRAPH_TOKENS = 8192
_H200_HBM_BYTES_FLOOR = 135 * (1024**3)
_B200_HBM_BYTES_FLOOR = 170 * (1024**3)
_B300_HBM_BYTES_FLOOR = 240 * (1024**3)


def max_backbone_graph_tokens(device: torch.device | int | str | None = None) -> int:
    """Device-HBM-aware token ceiling for full-backbone CUDA Graph capture (20k H200, 16k B300, 12k B200)."""
    override = env_int("HALO_INKLING2_CUDAGRAPH_MAX_TOKENS", None)
    if override is not None:
        return max(0, int(override))
    if device is not None and torch.cuda.is_available():
        dev = torch.device(device)
        if dev.type == "cuda":
            total_bytes = int(torch.cuda.get_device_properties(dev).total_memory)
            major, _ = torch.cuda.get_device_capability(dev)
            if total_bytes >= _B300_HBM_BYTES_FLOOR:
                return 16384
            if total_bytes >= _B200_HBM_BYTES_FLOOR:
                return 12288
            if major == 9 and total_bytes >= _H200_HBM_BYTES_FLOOR:
                return 20480
    return _DEFAULT_MAX_BACKBONE_GRAPH_TOKENS


def cudagraph_enabled() -> bool:
    """Whether Inkling 2 static-shape CUDA Graph capture is enabled (default on for SM90+, opt-out via ``0``)."""
    return env_flag("HALO_INKLING2_CUDAGRAPH", True)


def _tensor_signature(t: torch.Tensor) -> tuple[tuple[int, ...], torch.dtype, torch.device, bool]:
    return (tuple(t.shape), t.dtype, t.device, t.requires_grad)


class StaticLayerGraphCache:
    """Per-signature cache of ``torch.cuda.make_graphed_callables`` wrappers with automatic eager fallback."""

    def __init__(self, *, max_entries: int | None = None, warmup_iters: int = 2, max_evictions: int | None = None):
        env_max = env_int("HALO_INKLING2_CUDAGRAPH_MAX_ENTRIES", None)
        self.max_entries = env_max if env_max is not None else (max_entries if max_entries is not None else 1)
        env_evict = env_int("HALO_INKLING2_CUDAGRAPH_MAX_EVICTIONS", None)
        self.max_evictions = (
            env_evict if env_evict is not None else (max_evictions if max_evictions is not None else 3)
        )
        env_warmup = env_int("HALO_INKLING2_CUDAGRAPH_WARMUP_ITERS", None)
        self.warmup_iters = max(1, int(env_warmup if env_warmup is not None else warmup_iters))
        self._graphs: dict[tuple[Any, ...], Callable[..., Any]] = {}
        self._seen_counts: dict[tuple[Any, ...], int] = {}
        self._failed_keys: set[tuple[Any, ...]] = set()
        self._evictions: int = 0
        self._capturing: bool = False

    @property
    def num_captured(self) -> int:
        return len(self._graphs)

    @property
    def num_failed(self) -> int:
        return len(self._failed_keys)

    @property
    def is_capturing(self) -> bool:
        return self._capturing

    def clear(self, *, count_eviction: bool = False) -> None:
        had_graphs = bool(self._graphs)
        self._graphs.clear()
        if count_eviction:
            if had_graphs:
                self._evictions += 1
        else:
            self._seen_counts.clear()
            self._failed_keys.clear()
            self._evictions = 0
        self._capturing = False
        if had_graphs:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def make_key(self, owner_id: int, call_idx: int, tensor_args: tuple[torch.Tensor, ...]) -> tuple[Any, ...]:
        return (owner_id, call_idx, tuple(_tensor_signature(t) for t in tensor_args))

    def try_replay(self, key: tuple[Any, ...], tensor_args: tuple[torch.Tensor, ...]) -> torch.Tensor | None:
        """Replay an eligible signature without rebuilding the model's capture plan."""
        if key in self._graphs:
            try:
                return self._graphs[key](*tensor_args)
            except torch.cuda.OutOfMemoryError as exc:
                logger.warning("Inkling 2 CUDA Graph replay OOM for %s; falling back to eager: %s", key[:2], str(exc))
            del self._graphs[key]
            self._failed_keys.add(key)
            gc.collect()
            torch.cuda.empty_cache()
        return None

    def run_or_capture(
        self,
        key: tuple[Any, ...],
        module: nn.Module,
        tensor_args: tuple[torch.Tensor, ...],
        call_fn: Callable[..., torch.Tensor],
        *,
        skip_first_step: bool = False,
        minimum_free_bytes: int = 0,
    ) -> torch.Tensor:
        """Replay a captured CUDA Graph for ``key``, capture on first eligible call, or fall back to eager."""
        if (
            self._capturing
            or not cudagraph_enabled()
            or not tensor_args
            or not all(t.is_cuda for t in tensor_args)
            or torch.compiler.is_compiling()
        ):
            return call_fn(*tensor_args)

        replayed = self.try_replay(key, tensor_args)
        if replayed is not None:
            return replayed
        if key in self._failed_keys:
            return call_fn(*tensor_args)

        seen = self._seen_counts.get(key, 0)
        self._seen_counts[key] = seen + 1
        if skip_first_step and seen == 0:
            return call_fn(*tensor_args)

        # Never capture mid-gradient-accumulation when trainable params already hold unconsumed gradients.
        trainable_params = [p for p in module.parameters() if p.requires_grad]
        if any(p.grad is not None for p in trainable_params):
            return call_fn(*tensor_args)

        if self._graphs and len(self._graphs) >= self.max_entries:
            # Release prior shape's private graph memory pool before capturing a new shape.
            self._graphs.clear()
            self._evictions += 1
            gc.collect()
            torch.cuda.empty_cache()

        # Stop capturing on continuously varying sequence lengths (e.g. unpacked GRPO/DPO) to avoid pool churn.
        if self.max_evictions > 0 and self._evictions >= self.max_evictions:
            return call_fn(*tensor_args)

        self._capturing = True
        try:
            graphed = self._capture(module, tensor_args, call_fn, release_warmup=skip_first_step)
            if minimum_free_bytes:
                # Count the private pool as unavailable: FLCE and the optimizer allocate outside it.
                torch.cuda.empty_cache()
                free, _ = torch.cuda.mem_get_info(tensor_args[0].device)
                if free < minimum_free_bytes:
                    raise torch.cuda.OutOfMemoryError(f"{free} bytes free after capture; need {minimum_free_bytes}")
            result = graphed(*tensor_args)
        except Exception as exc:
            logger.warning(
                "Inkling 2 CUDA Graph capture skipped for key %s (%s); falling back to eager.", key[:2], str(exc)
            )
            self._failed_keys.add(key)
            graphed = None
        else:
            self._graphs[key] = graphed
            return result
        finally:
            self._capturing = False
            for p in trainable_params:
                p.grad = None

        # The exception traceback owns the failed capture's frames, tensors and pool until we leave `except`.
        gc.collect()
        torch.cuda.empty_cache()
        return call_fn(*tensor_args)

    def _capture(self, module, tensor_args, call_fn, *, release_warmup=False):
        class _CallableWrapper(nn.Module):
            def __init__(self):
                super().__init__()
                self.target_module = module

            def parameters(self, recurse: bool = True):
                # make_graphed_callables passes every listed parameter through Function.apply on each replay.
                # The graph reads frozen banks at their captured addresses; only trainable weights need edges.
                return (p for p in super().parameters(recurse) if p.requires_grad)

            def forward(self, *xs: torch.Tensor) -> torch.Tensor:
                with capture_cast_scope():
                    return call_fn(*xs)

        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        # Replay writes into these addresses; never alias the caller's live input or embedding storage.
        sample_args = tuple(t.detach().clone().requires_grad_(t.requires_grad) for t in tensor_args)
        target = _CallableWrapper()
        active = torch.is_autocast_enabled("cuda")
        dtype = torch.get_autocast_dtype("cuda") if active else None
        with (
            torch.cuda.stream(torch.cuda.current_stream()),
            torch.amp.autocast("cuda", enabled=active, dtype=dtype, cache_enabled=False),
        ):
            if release_warmup:
                # Keep the last warmup output and parameter gradients out of the private pool's lifetime.
                stream = torch.cuda.Stream(device=sample_args[0].device)
                stream.wait_stream(torch.cuda.current_stream())
                inputs = tuple(t for t in (*sample_args, *target.parameters()) if t.requires_grad)
                with torch.cuda.stream(stream):
                    for _ in range(self.warmup_iters):
                        output = target(*sample_args)
                        torch.autograd.grad(output, inputs, torch.ones_like(output), allow_unused=True)
                        del output
                stream.synchronize()
                gc.collect()
                torch.cuda.empty_cache()
            return torch.cuda.make_graphed_callables(
                target, sample_args, num_warmup_iters=0 if release_warmup else self.warmup_iters, allow_unused_input=True
            )


_global_graph_cache = StaticLayerGraphCache()


def get_inkling2_graph_cache() -> StaticLayerGraphCache:
    return _global_graph_cache
