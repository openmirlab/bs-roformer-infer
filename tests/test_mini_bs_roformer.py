"""Mini-BS-RoFormer: tiny-model unit tests (CPU, offline) and registry/selection contracts.

Covers the independent implementation in bs_roformer.mini_bs_roformer without any real
weights: forward shapes for lengths that need time-compression padding, a strict
safetensors round trip with the exact published key layout, the install hint when the
optional `safetensors` package is missing, config validation, model selection through
get_model_from_config / registry metadata, and an end-to-end demix_track pass.
The real-weights golden digest lives in test_mini_golden.py.

Reads: bs_roformer.mini_bs_roformer, bs_roformer.utils, bs_roformer.model_registry,
bs_roformer.checkpoints
"""

from __future__ import annotations

import builtins
import json

import pytest
import torch
from ml_collections import ConfigDict

from bs_roformer.checkpoints import checkpoint_metadata
from bs_roformer.mini_bs_roformer import (
    MINI_VARIATION,
    SAFETENSORS_HINT,
    MiniBSRoformer,
    MiniBSRoformerConfig,
    load_mini_config,
    load_mini_model,
    load_safetensors,
)
from bs_roformer.model_registry import MODEL_REGISTRY
from bs_roformer.utils import demix_track, get_model_from_config, load_checkpoint_state

SLUG = "roformer-model-bs-roformer-mini-v2-5-46m-by-hidolen"

TINY = dict(
    hidden_size=32, num_hidden_layers=2, head_dim=8, num_attention_heads=4,
    num_key_value_heads=2, intermediate_size=48, register_token_num=2,
    num_input_channels=2, num_stems=4, band_proj_size=16, time_conv_length=4,
    stft_n_fft=64, stft_n_fft_out=32, stft_hop_length=8,
    freqs_per_bands=(3, 6, 8, 16), freqs_per_bands_out=(2, 3, 4, 8),
    wave_chunk_size=1600,
)


def _tiny(seed=0) -> MiniBSRoformer:
    torch.manual_seed(seed)
    model = MiniBSRoformer.from_config(TINY)
    for p in model.parameters():  # zero-initialised params would make every test vacuous
        torch.nn.init.normal_(p, std=0.1)
    return model.eval()


def test_forward_shape_and_finite_for_lengths_needing_padding():
    model = _tiny()
    for samples in (1600, 1537, 800):  # frame counts 201, 193, 101: none divisible by 4
        out = model(torch.randn(2, 2, samples))
        assert out.shape == (2, 4, 2, samples)
        assert torch.isfinite(out).all()


def test_forward_is_deterministic_and_batch_independent():
    model = _tiny()
    x = torch.randn(2, 2, 1600)
    full = model(x)
    assert torch.equal(full, model(x))
    assert torch.allclose(full[1], model(x[1:])[0], atol=1e-5)


def test_state_dict_has_the_published_key_layout():
    keys = set(_tiny().state_dict())
    for expected in (
        "freq_domain_model.freq_pooling.probe",
        "freq_domain_model.time_pooling.attn.q_proj.weight",
        "freq_domain_model.time_pooling.mlp_layernorm.scale",
        "freq_domain_model.mask_model.band_split.to_features.0.0.scale",
        "freq_domain_model.mask_model.band_split.to_features.3.1.weight",
        "freq_domain_model.mask_model.encoder.register_tokens",
        "freq_domain_model.mask_model.encoder.layers.1.1.layers.0.self_attn.k_proj.weight",
        "freq_domain_model.mask_model.encoder.final_norm.scale",
        "freq_domain_model.mask_model.time_conv.gate_proj.weight",
        "freq_domain_model.mask_model.time_deconv_norm.scale",
        "freq_domain_model.mask_model.mask_estimator.to_gate_mlps.2.weight",
    ):
        assert expected in keys
    # windows and rotary tables are recomputed, never stored
    assert not any("window" in k or "inv_freq" in k for k in keys)


def test_safetensors_round_trip_is_strict_and_exact(tmp_path):
    save_file = pytest.importorskip("safetensors.torch").save_file
    model = _tiny(1)
    (tmp_path / "config.json").write_text(json.dumps({**TINY, "model_type": "bs_roformer"}))
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(tmp_path / "model.safetensors"))

    loaded, config = load_mini_model(tmp_path / "config.json", tmp_path / "model.safetensors")
    x = torch.randn(1, 2, 1600)
    assert torch.equal(model(x), loaded(x))
    assert config.inference.chunk_size == TINY["wave_chunk_size"]
    assert config.training.instruments == ["bass", "drums", "other", "vocals"]

    # the generic loader the CLI/session use must route .safetensors too
    state = load_checkpoint_state(tmp_path / "model.safetensors")
    assert set(state) == set(model.state_dict())

    # strict loading: a missing tensor is an error, not a silent random layer
    del state["freq_domain_model.time_pooling.probe"]
    with pytest.raises(RuntimeError, match="Missing key"):
        MiniBSRoformer.from_config(TINY).load_state_dict(state)


def test_missing_safetensors_gives_an_install_hint(monkeypatch):
    real_import = builtins.__import__

    def blocked(name, *args, **kwargs):
        if name == "safetensors" or name.startswith("safetensors."):
            raise ImportError("No module named 'safetensors'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked)
    with pytest.raises(ImportError) as err:
        load_safetensors("whatever.safetensors")
    assert "bs-roformer-infer[mini]" in str(err.value)
    assert str(err.value) == SAFETENSORS_HINT


@pytest.mark.parametrize(
    "patch, message",
    [
        ({"freqs_per_bands": (3, 6, 8, 15)}, "stft_n_fft"),
        ({"freqs_per_bands_out": (2, 3, 4)}, "equal length"),
        ({"freqs_per_bands_out": (2, 3, 4, 7)}, "stft_n_fft_out"),
        ({"num_key_value_heads": 3}, "multiple"),
    ],
)
def test_config_validation(patch, message):
    with pytest.raises(ValueError, match=message):
        MiniBSRoformerConfig.from_mapping({**TINY, **patch})


def test_config_ignores_unknown_transformers_bookkeeping(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({**TINY, "architectures": ["x"], "auto_map": {}, "dtype": "bfloat16"}))
    config = load_mini_config(path, {"num_overlap": 4, "instruments": ["a", "b", "c", "d"]})
    assert config.inference.num_overlap == 4
    assert list(config.training.instruments) == ["a", "b", "c", "d"]


def test_get_model_from_config_selects_the_mini_family():
    config = ConfigDict({"model": TINY})
    model = get_model_from_config("bs_roformer", config, model_variation=MINI_VARIATION)
    assert isinstance(model, MiniBSRoformer)


def test_registry_entry_declares_variation_inference_and_artifacts():
    entry = MODEL_REGISTRY.get(SLUG)
    assert entry.variation == MINI_VARIATION
    assert entry.default_sources == ["bass", "drums", "other", "vocals"]
    assert entry.checkpoint.endswith(".safetensors") and entry.config.endswith(".json")
    meta = checkpoint_metadata(SLUG)
    assert meta["license"] == "cc-by-nc-4.0"
    assert meta["inference"] == {
        "chunk_size": 352800, "num_overlap": 2, "instruments": ["bass", "drums", "other", "vocals"],
    }
    assert "HiDolen/Mini-BS-RoFormer-V2.5-46.2M/resolve/" in meta["artifacts"][0]["url"]


def test_demix_track_runs_the_tiny_model_end_to_end():
    model = _tiny()
    config = load_mini_config_from_dict(TINY)
    mix = torch.randn(2, 4000)
    stems, _ = demix_track(config, model, mix, "cpu")
    assert list(stems) == ["bass", "drums", "other", "vocals"]
    for audio in stems.values():
        assert audio.shape == (2, 4000)
        assert (audio != 0).any() and abs(audio).max() < 1e3


def load_mini_config_from_dict(raw):
    return ConfigDict({
        "model": raw,
        "training": {"instruments": ["bass", "drums", "other", "vocals"], "target_instrument": None},
        "inference": {"chunk_size": raw["wave_chunk_size"], "num_overlap": 2},
    })


def _reference_separation(model, mix, chunk, gap, ntail=None):
    """Straightforward restatement of the whole-track rule, written for this test only.

    hop = chunk // 2; fade = chunk // 10 on each side inside `gap` zero samples; zero-pad
    the tail to a whole number of hops; weight-normalised sum of per-chunk outputs.
    """
    hop, fade = chunk // 2, chunk // 10
    length = mix.shape[-1]
    count = 1
    while (count - 1) * hop + chunk < length:
        count += 1
    total = (count - 1) * hop + chunk
    wave = torch.cat([mix, torch.zeros(mix.shape[0], total - length)], dim=-1)
    win = torch.zeros(chunk)
    for k in range(chunk - 2 * gap):
        v = 1.0
        if k < fade:
            v = k / (fade - 1)
        if k >= chunk - 2 * gap - fade:
            v = (chunk - 2 * gap - 1 - k) / (fade - 1)
        win[gap + k] = v
    acc = torch.zeros(4, mix.shape[0], total)
    wsum = torch.zeros(total)
    for i in range(count):
        part = wave[:, i * hop:i * hop + chunk]
        with torch.no_grad():
            acc[..., i * hop:i * hop + chunk] += model(part[None])[0] * win
        wsum[i * hop:i * hop + chunk] += win
    return (acc / wsum.clamp_min(1e-8))[..., :length]


@pytest.mark.parametrize("gap", [0, 100])
@pytest.mark.parametrize("length", [1600, 2500, 4001])
def test_whole_track_follows_the_family_chunking(gap, length):
    model = _tiny()
    config = load_mini_config_from_dict(TINY)
    config.inference.gap_size = gap
    mix = torch.randn(2, length)
    stems, _ = demix_track(config, model, mix, "cpu")
    got = torch.from_numpy(torch.stack([torch.as_tensor(stems[k]) for k in stems]).numpy())
    want = _reference_separation(model, mix, TINY["wave_chunk_size"], gap)
    assert got.shape == want.shape == (4, 2, length)
    assert torch.allclose(got, want, atol=1e-6, rtol=0)
