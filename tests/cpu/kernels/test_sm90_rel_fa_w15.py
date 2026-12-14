"""Inkling-2-Mini compact BF16 bands: Hopper code generation and CUDA reference checks."""

import subprocess

import pytest
import torch
import triton
from torch.utils._python_dispatch import TorchDispatchMode
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.compiler import compile as triton_compile

from halo.models.attention import inkling2_fa4_sm100 as fa
from halo.models.attention import inkling2_relative_flex as flex

_SCALE = 128**-0.5
_EXTENT = 1024


def _compile(kernel, tile, *, strided=False, **specializations):
    m, n, warps, stages = tile
    constants = dict(
        HEAD_DIM=128, WINDOW=1024, EXTENT=1024, GQA_GROUP=3, BLOCK_M=m, BLOCK_N=n, ALIGNED_BAND=True, **specializations
    )
    kv = kernel is fa._rel_fa_bwd_dkdv_kernel
    streamed = ("Q_ptr", "dOut_ptr") if kv else ("K_ptr", "V_ptr")

    signature = {}
    for name in kernel.arg_names:
        if name in constants:
            continue
        if name in streamed:
            prefix = "1,1," if strided else ""
            signature[name] = f"tensordesc<bf16[{prefix}{m if kv else n},128]>"
        elif name.startswith("stride_") or name == "seq_len":
            signature[name] = "i32"
        elif name == "sm_scale":
            signature[name] = "fp32"
        elif name in ("Lse_ptr", "Delta_ptr"):
            signature[name] = "*fp32"
        else:
            signature[name] = "*bf16"
    attrs = {
        (kernel.arg_names.index(n),): [["tt.divisibility", 16]]
        for n in signature
        if n not in (*streamed, "sm_scale", "stride_sl", "stride_sh")
    }
    source = ASTSource(fn=kernel, signature=signature, constexprs=constants, attrs=attrs)
    return triton_compile(source, target=GPUTarget("cuda", 90, 32), options={"num_warps": warps, "num_stages": stages})


@pytest.mark.parametrize("strided", [False, True])
@pytest.mark.parametrize("long_band", [False, True])
def test_packed_band_cubins(tmp_path, strided, long_band):
    fwd = fa._LONG_FWD if long_band else fa._PACKED_FWD
    dq = fa._LONG_DQ if long_band else fa._PACKED_DQ
    dkdv = fa._LONG_DKDV if long_band else fa._PACKED_DKDV
    for kernel, tile, options in (
        (fa._inkling2_rel_fa_fwd_kernel, fwd, {"HAS_SINK": True}),
        (fa._inkling2_rel_fa_fwd_kernel, fwd, {"HAS_SINK": False}),
        (fa._rel_fa_bwd_dq_dpb_kernel, dq, {"NEED_DPB": True, "P_ptr": None, "P_WIDTH": 0}),
        (fa._rel_fa_bwd_dkdv_kernel, dkdv, {}),
    ):
        compiled = _compile(kernel, tile, strided=strided, **options)
        assert compiled.asm["cubin"] and compiled.metadata.shared <= 227 * 1024
        assert compiled.metadata.global_scratch_size == 0
        ptx = compiled.asm["ptx"]
        assert "cp.async.bulk.tensor" in ptx and "wgmma.mma_async" in ptx
        # ptxas can introduce spills even when there are no explicit PTX local loads.
        sass = compiled.asm["sass"]
        assert "LDL" not in sass and "STL" not in sass
        assert "HGMMA" in sass
        # Offline compilation has no runtime n_regs. Check ptxas's allocation for each descriptor layout.
        cubin = tmp_path / "band.cubin"
        cubin.write_bytes(compiled.asm["cubin"])
        usage = subprocess.check_output([triton.knobs.nvidia.cuobjdump.path, "-res-usage", cubin], text=True)
        n_regs = int(usage.split("REG:", 1)[1].split()[0])
        print(
            kernel.__name__, tile, "strided", strided, options,
            "REG", n_regs, "SASS", sass.count(";"), "HGMMA", sass.count("HGMMA"),
            "DEPBAR", sass.count("WARPGROUP.DEPBAR"), "UTMALDG", sass.count("UTMALDG"),
        )
        assert n_regs <= 255 and "STACK:0 " in usage and "LOCAL:0 " in usage, usage
        if kernel is fa._rel_fa_bwd_dq_dpb_kernel and long_band:
            assert sass.count("WARPGROUP.DEPBAR") <= 4
        assert "UTMALDG" in sass and "HMMA" not in sass
        # A serialized WGMMA pipeline waits after every individual K=16 instruction.
        assert sass.count("WARPGROUP.DEPBAR") < sass.count("HGMMA")
        if kernel is fa._rel_fa_bwd_dkdv_kernel:
            # A 64-query contraction should fill both score and gradient WGMMA tiles.
            assert "HGMMA.64x64x16" in sass and "HGMMA.64x128x16" in sass
            assert "HGMMA.64x32x16" not in sass


@pytest.mark.parametrize(
    "batch,length,wide",
    [(1, 1024, False), (3, 1024, False), (4, 1024, True), (16, 1024, True), (1, 2048, True),
     (8, 2048, True), (5, 4096, True), (2, 8192, True), (1, 16384, True), (1, 32768, True)],
)
def test_compact_dispatch(monkeypatch, batch, length, wide):
    assert fa._use_long_band_tiles(batch, length) is wide
    for key in ("FUSED_BIAS", "FUSED_DREL", "FUSED_BWD_BIAS"):
        monkeypatch.delenv(f"HALO_SM90_REL_FA_{key}", raising=False)
    q, k = (torch.empty(batch, length, heads, 128, device="meta", dtype=torch.bfloat16) for heads in (24, 8))
    packed = fa._supports_packed_band(q, k, _EXTENT)
    for window in (1023, None):
        hybrid = window is None and length > _EXTENT
        assert all(fa._sm90_rel_fa_fusions(batch, length, window, hybrid, packed=packed))
    monkeypatch.setenv("HALO_SM90_REL_FA_FUSED_BWD_BIAS", "0")
    assert not fa._sm90_rel_fa_fusions(batch, length, 1023, False, packed=True).bwd_bias


def _inputs(batch, length, *, strided=False):
    torch.manual_seed(154)

    def rand(heads, width=128):
        shape = (batch, heads, length, width) if strided else (batch, length, heads, width)
        x = torch.randn(shape, dtype=torch.bfloat16, device="cuda")
        return x.transpose(1, 2) if strided else x

    q, k, v, do = (rand(h) for h in (24, 8, 8, 24))
    rel = rand(24, 16).transpose(1, 2)
    sink = rand(24, 1).transpose(1, 2)
    proj = torch.randn(16, _EXTENT, device="cuda", dtype=q.dtype) * 0.1
    return tuple(x.requires_grad_() for x in (q, k, v, rel, sink)), proj, do


def _heads(x):
    return x.float().transpose(1, 2).repeat_interleave(3, dim=1)


def _reference(inputs, proj, do, sliding, positions=None):
    # Differentiate dense FP32 rows in chunks so long sequences never need an S x S allocation.
    q, k, v, rel, sink = inputs
    out, lse = torch.empty_like(q, dtype=torch.float32), torch.empty_like(sink[..., 0], dtype=torch.float32)
    grads = [torch.zeros_like(x, dtype=torch.float32) for x in inputs]
    ix = torch.arange(q.size(1), device=q.device)
    docs = (positions == 0).cumsum(1) if positions is not None else None
    for start in range(0, q.size(1), 256):
        rows = slice(start, start + 256)
        keys = slice(max(0, start - _EXTENT + 1) if sliding else 0, start + 256)
        dist = ix[rows, None] - ix[None, keys]
        valid = dist >= 0
        if sliding:
            valid &= dist < _EXTENT
        if docs is not None:
            valid = valid & (docs[:, None, rows, None] == docs[:, None, None, keys])
        slices = (q[:, rows], k[:, keys], v[:, keys], rel[:, :, rows], sink[:, :, rows])
        x, y, z, r, s = (t.detach().float().requires_grad_() for t in slices)
        logits = (x.transpose(1, 2) @ _heads(y).transpose(-1, -2)) * _SCALE
        bias = (r @ proj.float()).gather(-1, dist.clamp(0, _EXTENT - 1).expand_as(logits))
        logits = logits + torch.where(dist < _EXTENT, bias, 0.0)
        scores = torch.cat((logits.masked_fill(~valid, -torch.inf), s), dim=-1)
        result = (scores.softmax(-1)[..., :-1] @ _heads(z)).transpose(1, 2)
        out[:, rows] = result.detach()
        lse[:, :, rows] = scores.detach().logsumexp(-1)
        dx, dy, dz, dr, ds = torch.autograd.grad(result, (x, y, z, r, s), do[:, rows].float())
        grads[0][:, rows] = dx
        grads[1][:, keys] += dy
        grads[2][:, keys] += dz
        grads[3][:, :, rows] = dr
        grads[4][:, :, rows] = ds
    return out, lse, *grads


def _far_scores(q, k):
    scores = q.float().transpose(1, 2) @ _heads(k).transpose(-1, -2) * _SCALE
    mask = torch.ones(scores.shape[-2:], dtype=torch.bool, device=q.device).triu(1)
    return scores.masked_fill(mask, -torch.inf)


def _far_forward(q, k, v, *args, **kwargs):
    assert args[-1] == _SCALE and kwargs["causal"]
    scores = _far_scores(q, k)
    out = scores.softmax(-1) @ _heads(v)
    return out.transpose(1, 2).to(q.dtype), scores.logsumexp(-1)


def _far_backward(do, q, k, v, out, lse, *args):
    # FA3 accepts the *merged* normalization and output, not a second locally normalized softmax.
    dq, dk, dv, scale, causal = args[6:11]
    assert scale == _SCALE and causal
    p = torch.exp(_far_scores(q, k) - lse[..., None])
    delta = (do.float() * out.float()).sum(-1).transpose(1, 2)
    grad = do.float().transpose(1, 2)
    ds = p * (grad @ _heads(v).transpose(-1, -2) - delta[..., None])
    dq.copy_((ds @ _heads(k) * scale).transpose(1, 2))
    for dst, partial in (
        (dk, ds.transpose(-1, -2) @ q.float().transpose(1, 2) * scale),
        (dv, p.transpose(-1, -2) @ grad),
    ):
        dst.copy_(partial.unflatten(1, (-1, 3)).sum(2).transpose(1, 2))


@pytest.fixture
def hopper(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    # SM86 emulates host descriptors. Its 99 KiB shared-memory limit fits one 64x64
    # backward warpgroup, not both. Compile the full Hopper tiles independently above.
    if torch.cuda.get_device_capability()[0] == 8:
        monkeypatch.setattr(fa, "_LONG_DQ", (64, 64, 4, 2))
        monkeypatch.setattr(fa, "_LONG_DKDV", (64, 64, 4, 3))
    if torch.cuda.get_device_capability()[0] != 9 or not fa._load_fa3():
        monkeypatch.setattr(fa, "_fa3_available", True)
        monkeypatch.setattr(fa, "_fa3_fwd", _far_forward)
        monkeypatch.setattr(fa, "_fa3_bwd", _far_backward)
    monkeypatch.setattr(fa, "get_device_capability", lambda device: (9, 0))
    for key in ("FUSED_BIAS", "FUSED_DREL", "FUSED_BWD_BIAS", "REPLAY"):
        monkeypatch.delenv(f"HALO_SM90_REL_FA_{key}", raising=False)
    monkeypatch.setenv("HALO_SM90_TRITON_TMA_FWD", "1")
    monkeypatch.setenv("HALO_FUSED_SINK_SCALE", "1")
    monkeypatch.setenv("HALO_SM90_FA3_HYBRID", "1")
    monkeypatch.setenv("HALO_SM90_FA3_FP8_FWD", "0")
    monkeypatch.setenv("HALO_SHORT_SEQ_FP32_DPB", "0")


def _run(inputs, proj, do, sliding):
    q, k, v, rel, sink = inputs
    out = fa.inkling2_fa4_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        fa.CompactRelativeBias(rel, proj),
        sink,
        scaling=_SCALE,
        sliding_window=_EXTENT if sliding else None,
    )
    saved = out.grad_fn.saved_tensors
    lse = saved[-1]
    # Only the output and LSE may add storage to the compact forward inputs.
    storage = {t.untyped_storage().data_ptr() for t in (*inputs, proj, out, lse)}
    assert all(t.untyped_storage().data_ptr() in storage for t in saved)
    return out.detach(), lse, *torch.autograd.grad(out, inputs, do)


def _compare(actual, expected):
    for name, got, ref in zip(("out", "lse", "dq", "dk", "dv", "drel", "dsink"), actual, expected, strict=True):
        error = (got.float() - ref).norm() / ref.norm()
        print(name, float(error))
        assert error < (0.0005 if name == "lse" else 0.01), (name, error)


@pytest.mark.parametrize(
    "batch,length,sliding",
    [(1, 1024, True), (16, 1024, True), (1, 4096, True), (5, 4096, True), (1, 16384, True), (1, 32768, True),
     (1, 1024, False), (2, 1536, False), (2, 2048, False)],
)
def test_reference(hopper, batch, length, sliding):
    inputs, proj, do = _inputs(batch, length, strided=not sliding)

    class NoBand(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            if isinstance(result, torch.Tensor):
                assert result.numel() < batch * 24 * length * _EXTENT, (func, result.shape)
            return result

    with NoBand():
        actual = _run(inputs, proj, do, sliding)
    _compare(actual, _reference(inputs, proj, do, sliding))


@pytest.mark.parametrize("sliding", [True, False])
@pytest.mark.parametrize("batch,length", [(1, 1024), (16, 1024), (1, 2048)])
def test_graph_replay(hopper, sliding, batch, length):
    inputs, proj, do = _inputs(batch, length)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        _run(inputs, proj, do, sliding)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        actual = _run(inputs, proj, do, sliding)
    for _ in range(2):
        with torch.no_grad():
            for t in (*inputs, do):
                t.normal_()
            proj.normal_(std=0.1)
        expected = _run(inputs, proj, do, sliding)
        graph.replay()
        for idx, (got, ref) in enumerate(zip(actual, expected, strict=True)):
            # External Hopper FA3 backward uses non-deterministic atomic reductions on dQ/dK/dV for far keys (>EXTENT).
            if idx in (2, 3, 4) and not sliding and length > _EXTENT:
                torch.testing.assert_close(got, ref, rtol=1e-2, atol=2e-3)
            else:
                torch.testing.assert_close(got, ref, rtol=0, atol=0)


@pytest.mark.parametrize("sliding", [True, False])
def test_document_restarts(hopper, monkeypatch, sliding):
    # The caller, not the single-document kernel, owns packed masks. Exercise a restart within a tile.
    inputs, proj, do = _inputs(1, 384)
    q, k, v, rel, sink = inputs
    positions = torch.cat([torch.arange(n, device=q.device) for n in (17, 256, 111)])[None]
    monkeypatch.setattr(flex, "_compiled_flex", flex.flex_attention)
    out, _ = flex.inkling2_relative_flex_attention(
        None,
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        None,
        _SCALE,
        position_bias=fa.CompactRelativeBias(rel, proj),
        sinks=sink,
        position_ids=positions,
        sliding_window=_EXTENT if sliding else None,
    )
    grads = torch.autograd.grad(out, inputs, do)
    reference = _reference(inputs, proj, do, sliding, positions)
    for got, ref in zip((out, *grads), (reference[0], *reference[2:]), strict=True):
        assert (got.float() - ref).norm() / ref.norm() < 0.01


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
