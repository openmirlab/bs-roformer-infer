"""Real-weights golden digests for the HTRoformer drum separator (CUDA, recorded profile only).

The digests were recorded from this package after its output was verified bit-identical to
the author's reference implementation on the same input (fp32 and CUDA autocast). The test
skips unless the cached checkpoint, a CUDA device and the recorded Torch/GPU profile are all
present, as bit-exact output is only claimed for that profile.

Reads: bs_roformer.utils, bs_roformer.inference, bs_roformer.checkpoints, torch, numpy, yaml
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from ml_collections import ConfigDict

from bs_roformer.checkpoints import checkpoint_metadata
from bs_roformer.inference import SafeLoaderWithTuple
from bs_roformer.utils import get_model_from_config, load_checkpoint_state, prepare_model_for_inference

FIXTURES = Path(__file__).parent / "fixtures/ht_roformer_golden"
MANIFEST = json.loads((FIXTURES / "manifest.json").read_text())
SLUG = "roformer-model-bs-roformer-drumsep-ht-by-sucial"
MODEL_DIR = Path("~/.cache/bs-roformer-infer").expanduser() / SLUG


def golden_waveform() -> np.ndarray:
    """Deterministic stereo input: noise plus a decaying low tone (left) and high tone (right)."""
    length = MANIFEST["waveform_shape"][-1]
    rng = np.random.default_rng(MANIFEST["seed"])
    t = np.arange(length) / MANIFEST["sample_rate"]
    left = 0.05 * rng.standard_normal(length) + 0.3 * np.sin(2 * np.pi * 110 * t) * np.exp(-6 * t)
    right = 0.05 * rng.standard_normal(length) + 0.2 * np.sin(2 * np.pi * 3000 * t) * np.exp(-12 * t)
    return np.stack([left, right])[None].astype(np.float32)


def digest(output: torch.Tensor) -> str:
    return hashlib.sha256(np.ascontiguousarray(output.float().cpu().numpy()).tobytes()).hexdigest()


def test_manifest_matches_registry_artifacts():
    artifacts = checkpoint_metadata(SLUG)["artifacts"]
    for kind, expected in (("checkpoint", MANIFEST["checkpoint_sha256"]), ("config", MANIFEST["config_sha256"])):
        assert next(a["sha256"] for a in artifacts if a["kind"] == kind) == expected
    assert golden_waveform().shape == tuple(MANIFEST["waveform_shape"])
    assert all(entry["reference_equal"] for entry in MANIFEST["outputs"].values())


def _real_assets():
    if not torch.cuda.is_available():
        pytest.skip("real HTRoformer checkpoint requires CUDA")
    if (
        torch.__version__ != MANIFEST["torch"]
        or torch.cuda.get_device_name(0) != MANIFEST["cuda_device"]
        or list(torch.cuda.get_device_capability(0)) != MANIFEST["cuda_capability"]
    ):
        pytest.skip("golden digests require the recorded Torch/CUDA profile")
    checkpoint, config_file = MODEL_DIR / "drumsep_ht_roformer.ckpt", MODEL_DIR / "drumsep_ht_roformer.yaml"
    if not checkpoint.is_file() or not config_file.is_file():
        pytest.skip("drumsep-ht-roformer checkpoint and config are not cached")
    return checkpoint, config_file


@pytest.mark.realweights
def test_outputs_match_golden_digests_recorded_against_the_reference():
    checkpoint, config_file = _real_assets()
    config = ConfigDict(yaml.load(config_file.read_text(), Loader=SafeLoaderWithTuple))
    model = get_model_from_config("bs_roformer", config, model_variation="ht_roformer")
    model.load_state_dict(load_checkpoint_state(checkpoint), strict=True)
    model = prepare_model_for_inference(model.to("cuda:0"), "cuda:0")
    audio = torch.from_numpy(golden_waveform()).to("cuda:0")
    with torch.no_grad():
        fp32 = model(audio)
        with torch.autocast("cuda"):
            amp = model(audio)
    assert list(fp32.shape) == MANIFEST["output_shape"]
    assert digest(fp32) == MANIFEST["outputs"]["fp32"]["sha256"]
    assert digest(amp) == MANIFEST["outputs"]["amp"]["sha256"]
