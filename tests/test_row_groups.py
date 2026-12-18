"""Verified row groups: each listed shape is bit-identical to an ungrouped Transformer call.

Bit-identity is a property of the kernels the stack picks, so this runs only on the stack
the table was measured on (RTX 4090, torch 2.9.1+cu128) and skips elsewhere with the reason.
"""
import pytest
import torch

from bs_roformer.bs_roformer import Transformer
from bs_roformer.utils import VERIFIED_ROW_GROUPS, _row_grouped

RECORDED = {"torch": "2.9.1+cu128", "device": "NVIDIA GeForce RTX 4090"}


def _recorded_stack():
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    have = {"torch": torch.__version__, "device": torch.cuda.get_device_name(0)}
    if have != RECORDED:
        pytest.skip(f"table recorded on {RECORDED}, running on {have}")


@pytest.mark.parametrize("shape", sorted(VERIFIED_ROW_GROUPS))
def test_listed_shape_is_bit_identical(shape):
    _recorded_stack()
    torch.manual_seed(0)
    rows, seq, dim = shape
    t = Transformer(dim=dim, depth=1, heads=8, dim_head=64, flash_attn=True).cuda().eval().requires_grad_(False)
    for p in t.parameters():
        p.data.normal_(0, 0.05)
    x = torch.randn(rows, seq, dim, device="cuda")
    with torch.no_grad(), torch.autocast("cuda"):
        ref, ref_v = t(x)
        t.forward = _row_grouped(t)
        out, out_v = t(x)
    assert torch.equal(out, ref) and torch.equal(out_v, ref_v)


def test_unlisted_shape_runs_ungrouped(monkeypatch):
    calls = []

    class Fake(torch.nn.Module):
        def forward(self, x, value_residual=None):
            calls.append(x.shape[0])
            return x * 2, None
    f = Fake()
    f.forward = _row_grouped(f)
    x = torch.ones(5, 7, 3)
    out, _ = f(x)
    assert calls == [5] and torch.equal(out, x * 2)
    monkeypatch.setitem(VERIFIED_ROW_GROUPS, (5, 7, 3), 2)
    calls.clear()
    out, _ = f(x)
    assert calls == [3, 2] and torch.equal(out, x * 2)
