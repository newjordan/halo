"""Static-shape CUDA Graph capture for Inkling-2-Mini uncheckpointed decoder calls.

Opt-in via ``HALO_INKLING2_CUDAGRAPH=1``: captures fixed-shape forward+backward pairs per call signature with
automatic fallback to eager execution on variable shapes or uncapturable operations."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn

from halo.env import env_flag, env_int

logger = logging.getLogger(__name__)


def cudagraph_enabled() -> bool:
    """Whether Inkling 2 static-shape CUDA Graph capture is enabled (``HALO_INKLING2_CUDAGRAPH=1``)."""
    return env_flag("HALO_INKLING2_CUDAGRAPH", False)


def _tensor_signature(t: torch.Tensor) -> tuple[tuple[int, ...], torch.dtype, torch.device, bool]:
    return (tuple(t.shape), t.dtype, t.device, t.requires_grad)


class StaticLayerGraphCache:
    """Per-layer-call cache of ``torch.cuda.make_graphed_callables`` wrappers keyed by input tensor signatures.

    A looped Inkling-2-Mini layer runs up to 3 times per forward pass with distinct ``block_states`` depths and
    optional ``messages``, so each ``(layer_id, pass_key, tensor_signatures)`` gets its own captured graph pair
    (forward + backward) with bounded cache cardinality to prevent memory growth on variable-length datasets.
    """

    def __init__(self, *, max_entries: int | None = None, warmup_iters: int = 3):
        env_max = env_int("HALO_INKLING2_CUDAGRAPH_MAX_ENTRIES", None)
        self.max_entries = env_max if env_max is not None else (max_entries if max_entries is not None else 64)
        self.warmup_iters = max(1, int(warmup_iters))
        self._graphs: dict[tuple[Any, ...], Callable[..., Any]] = {}
        self._failed_keys: set[tuple[Any, ...]] = set()
        self._pool = None

    @property
    def num_captured(self) -> int:
        return len(self._graphs)

    @property
    def num_failed(self) -> int:
        return len(self._failed_keys)

    def clear(self) -> None:
        self._graphs.clear()
        self._failed_keys.clear()
        self._pool = None

    def make_key(self, owner_id: int, call_idx: int, tensor_args: tuple[torch.Tensor, ...]) -> tuple[Any, ...]:
        return (owner_id, call_idx, tuple(_tensor_signature(t) for t in tensor_args))

    def run_or_capture(
        self,
        key: tuple[Any, ...],
        module: nn.Module,
        tensor_args: tuple[torch.Tensor, ...],
        call_fn: Callable[..., torch.Tensor],
    ) -> torch.Tensor:
        """Replay a captured CUDA Graph for ``key``, capture on first eligible CUDA call, or fall back to eager."""
        if (
            not cudagraph_enabled()
            or not tensor_args
            or not all(t.is_cuda for t in tensor_args)
            or torch.compiler.is_compiling()
            or key in self._failed_keys
        ):
            return call_fn(*tensor_args)

        graphed = self._graphs.get(key)
        if graphed is not None:
            return graphed(*tensor_args)

        if len(self._graphs) >= self.max_entries:
            return call_fn(*tensor_args)

        try:
            if self._pool is None:
                self._pool = torch.cuda.graph_pool_handle()

            class _CallableWrapper(nn.Module):
                def __init__(self, target_module: nn.Module, fn: Callable[..., torch.Tensor]):
                    super().__init__()
                    self.target_module = target_module
                    self._fn = fn

                def forward(self, *xs: torch.Tensor) -> torch.Tensor:
                    return self._fn(*xs)

            wrapper = _CallableWrapper(module, call_fn)
            sample_args = tuple(t.detach().clone().requires_grad_(t.requires_grad) for t in tensor_args)
            graphed = torch.cuda.make_graphed_callables(
                wrapper,
                sample_args,
                num_warmup_iters=self.warmup_iters,
                pool=self._pool,
                allow_unused_input=True,
            )
            self._graphs[key] = graphed
            return graphed(*tensor_args)
        except Exception as exc:
            logger.warning(
                "Inkling 2 CUDA Graph capture skipped for key %s (%s); falling back to eager.", key[:2], exc
            )
            self._failed_keys.add(key)
            return call_fn(*tensor_args)


_global_graph_cache = StaticLayerGraphCache()


def get_inkling2_graph_cache() -> StaticLayerGraphCache:
    return _global_graph_cache
