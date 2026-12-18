"""Mini-BS-RoFormer V2.5 real-weights golden: our implementation's output, recorded after parity.

The digest was recorded from this package's implementation only after the same weights and
the same audio chunk gave bit-identical output (torch.equal, max abs difference 0.0) against
the authors' reference model on CPU fp32 and on CUDA fp32 and bf16 (see CLAUDE.md). The
reference itself cannot live in the repo (CC BY-NC 4.0 code), so this test pins our output:
a coarse per-stem level check always, and the exact SHA-256 of the output bytes when the
recorded Torch build is the one running. Needs the checkpoint in the models dir
($BS_ROFORMER_MODELS_PATH or ~/.cache/bs-roformer-infer) and the optional safetensors package.

Reads: bs_roformer.download (ensure_model_assets), bs_roformer.mini_bs_roformer (load_mini_model)
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pytest
import torch

from bs_roformer.checkpoints import artifact_metadata

FIXTURES = Path(__file__).parent / "fixtures/mini_golden"
MANIFEST = json.loads((FIXTURES / "manifest.json").read_text())
SLUG = "roformer-model-bs-roformer-mini-v2-5-46m-by-hidolen"


def synthetic_mix(samples: int = 88200, sample_rate: int = 44100) -> torch.Tensor:
    """Deterministic stereo test signal: a few tones with slow amplitude motion plus noise."""
    gen = torch.Generator().manual_seed(MANIFEST["seed"])
    t = torch.arange(samples, dtype=torch.float64) / sample_rate
    tones = sum(
        a * torch.sin(2 * math.pi * f * t + p) * (0.6 + 0.4 * torch.sin(2 * math.pi * r * t))
        for a, f, p, r in ((0.25, 110.0, 0.0, 1.5), (0.2, 330.0, 1.0, 2.5), (0.15, 1250.0, 2.0, 0.7), (0.1, 5200.0, 0.3, 3.1))
    )
    noise = 0.05 * torch.randn(2, samples, generator=gen, dtype=torch.float64)
    left_right = torch.stack([tones, 0.8 * tones.roll(37)]) + noise
    return left_right.float().unsqueeze(0)


def run_model(checkpoint: Path, config: Path) -> torch.Tensor:
    from bs_roformer.mini_bs_roformer import load_mini_model

    torch.set_num_threads(1)
    model, _ = load_mini_model(config, checkpoint)
    with torch.no_grad():
        return model(synthetic_mix())


def summarize(out: torch.Tensor) -> dict:
    return {
        "shape": list(out.shape),
        "stem_rms": [float(out[0, s].double().pow(2).mean().sqrt()) for s in range(out.shape[1])],
        "sha256": hashlib.sha256(out.contiguous().numpy().tobytes()).hexdigest(),
    }


def test_manifest_matches_registry_artifacts():
    for kind, key in (("checkpoint", "checkpoint_sha256"), ("config", "config_sha256")):
        assert artifact_metadata(SLUG, kind)["sha256"] == MANIFEST[key]
    assert len(MANIFEST["output_sha256"]) == 64 and len(MANIFEST["stem_rms"]) == 4


@pytest.mark.realweights
def test_real_weights_output_matches_recorded_golden():
    pytest.importorskip("safetensors")
    from bs_roformer.download import ensure_model_assets

    try:
        checkpoint, config = ensure_model_assets(SLUG, download_missing=False)
    except FileNotFoundError:
        pytest.skip("Mini-BS-RoFormer V2.5 checkpoint is not cached")

    summary = summarize(run_model(checkpoint, config))
    assert summary["shape"] == MANIFEST["output_shape"]
    for got, want in zip(summary["stem_rms"], MANIFEST["stem_rms"]):
        assert got == pytest.approx(want, rel=1e-3, abs=1e-5)
    if torch.__version__ == MANIFEST["torch"]:
        assert summary["sha256"] == MANIFEST["output_sha256"]
