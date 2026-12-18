"""Mono models separate each channel on its own; identical channels run once."""
import numpy as np
import torch
from ml_collections import ConfigDict
from torch import nn

from bs_roformer import utils


class _Mono(nn.Module):
    audio_channels = 1

    def __init__(self):
        super().__init__()
        self.p = nn.Parameter(torch.zeros(1))
        self.calls = 0

    def forward(self, x):
        assert x.shape[1] == 1, "a mono model must only ever see one channel"
        self.calls += 1
        return torch.tanh(x * 1.7)        # [b, 1, t]: one stem, one channel


CONFIG = ConfigDict({"inference": {"chunk_size": 1000, "num_overlap": 2},
                     "training": {"instruments": ["noreverb", "reverb"], "target_instrument": "noreverb"}})


def test_stereo_input_is_separated_per_channel():
    t = torch.arange(5000, dtype=torch.float32)
    mix = torch.stack([torch.sin(t * 0.01), torch.cos(t * 0.013)])
    model = _Mono()
    out, _ = utils.demix_track(CONFIG, model, mix, "cpu")
    left, _ = utils.demix_track(CONFIG, _Mono(), mix[:1], "cpu")
    right, _ = utils.demix_track(CONFIG, _Mono(), mix[1:], "cpu")
    assert out["noreverb"].shape == (2, 5000)
    assert np.array_equal(out["noreverb"][0], left["noreverb"][0])
    assert np.array_equal(out["noreverb"][1], right["noreverb"][0])


def test_identical_channels_run_once():
    x = torch.sin(torch.arange(5000, dtype=torch.float32) * 0.01)
    once, twice = _Mono(), _Mono()
    out, _ = utils.demix_track(CONFIG, once, torch.stack([x, x]), "cpu")
    utils.demix_track(CONFIG, twice, torch.stack([x, x + 1e-3]), "cpu")
    assert once.calls * 2 == twice.calls
    assert np.array_equal(out["noreverb"][0], out["noreverb"][1])
