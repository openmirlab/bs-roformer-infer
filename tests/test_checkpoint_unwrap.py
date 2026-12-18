"""load_checkpoint_state unwraps full training checkpoints the way upstream MSST does."""
import torch

from bs_roformer.utils import load_checkpoint_state


def _save(tmp_path, obj):
    p = tmp_path / "c.ckpt"
    torch.save(obj, p)
    return p


def test_plain_state_dict_unchanged(tmp_path):
    w = {"a.weight": torch.ones(2)}
    assert list(load_checkpoint_state(_save(tmp_path, w))) == ["a.weight"]


def test_training_checkpoint_is_unwrapped(tmp_path):
    w = {"a.weight": torch.ones(2)}
    for wrapper in ("state", "state_dict", "model_state_dict"):
        got = load_checkpoint_state(_save(tmp_path, {wrapper: w, "optimizer": {"x": 1}, "epoch": 3}))
        assert list(got) == ["a.weight"], wrapper


def test_compile_prefix_is_stripped(tmp_path):
    got = load_checkpoint_state(_save(tmp_path, {"model_state_dict": {"_orig_mod.a.weight": torch.ones(2)}}))
    assert list(got) == ["a.weight"]
