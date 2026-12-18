"""Unit tests for the HTRoformer hybrid drum model (tiny random weights, CPU only).

Covers shape/forward behaviour, strict state_dict round-trips, config-driven construction
through get_model_from_config (selector and unknown-key rejection), the chunk-length
contract, the demix_track path with an `overlap`-style config, and the registry entry.

Reads: bs_roformer.ht_roformer, bs_roformer.utils, bs_roformer.model_registry, ml_collections, torch
"""

import pytest
import torch
from ml_collections import ConfigDict

from bs_roformer.checkpoints import checkpoint_metadata
from bs_roformer.ht_roformer import HTRoformer
from bs_roformer.model_registry import MODEL_REGISTRY
from bs_roformer.utils import demix_track, get_model_from_config

SLUG = "roformer-model-bs-roformer-drumsep-ht-by-sucial"

TINY = dict(
    dim=32, depth=4, num_stems=3, heads=2, dim_head=16, time_channels=(8, 16, 24, 32),
    bridge_layers=(0, 2), freqs_per_bands=(1000, 25), mlp_expansion_factor=2,
)


def tiny_model(**overrides):
    torch.manual_seed(0)
    return HTRoformer(**{**TINY, **overrides}).eval()


def tiny_config(**model_overrides):
    return ConfigDict({
        "model": {**TINY, **model_overrides},
        "audio": {"chunk_size": 4096},
        "inference": {"overlap": 2},
        "training": {"instruments": ["a", "b", "c"], "target_instrument": None},
    })


def test_forward_shape_and_finite():
    out = tiny_model()(torch.randn(2, 2, 4096))
    assert out.shape == (2, 3, 2, 4096)
    assert torch.isfinite(out).all()


def test_output_modes_sum_is_spectral_plus_time():
    x = torch.randn(1, 2, 4096)
    model = tiny_model()
    total = model(x)
    model.output_mode = "spectral"
    spectral = model(x)
    model.output_mode = "time"
    time = model(x)
    torch.testing.assert_close(total, spectral + time)
    with pytest.raises(ValueError):
        HTRoformer(**TINY, output_mode="bogus")


def test_strict_state_dict_round_trip_and_published_key_names():
    model = tiny_model()
    state = model.state_dict()
    for key in ("linear_62_bias_0", "linear_64_bias_0", "linear_78_bias_0", "linear_79_bias_0",
                "rotary_embed.freqs", "layers.0.0.layers.0.0.to_qkv.bias",
                "cross_bridges.0.time_cross.q.bias", "cross_bridges.0.freq_cross.scale",
                "time_encoder.0.dconv_layers.1.res_scale", "time_decoder.2.skip_proj.weight",
                "time_output_conv.weight"):
        assert key in state, key
    other = HTRoformer(**TINY)
    assert not other.load_state_dict(state, strict=True).missing_keys
    x = torch.randn(1, 2, 2048)
    assert torch.equal(other.eval()(x), model(x))


def test_shared_biases_are_one_parameter():
    model = tiny_model()
    qkv = model.layers[0][0].layers[0][0].to_qkv.bias
    assert qkv is model.linear_62_bias_0
    assert model.layers[3][1].layers[0][0].to_qkv.bias is qkv
    assert model.cross_bridges[1].time_cross.q.bias is model.linear_78_bias_0


def test_without_shared_bias_has_no_bias_params():
    assert not any("bias_0" in key for key in tiny_model(use_shared_bias=False).state_dict())


def test_chunk_length_must_be_a_hop_multiple():
    with pytest.raises(ValueError, match="multiple of 1024"):
        tiny_model()(torch.randn(1, 2, 4000))


def test_construction_validates_branch_geometry():
    with pytest.raises(ValueError, match="stft_hop_length"):
        HTRoformer(**TINY, stft_hop_length=512)
    with pytest.raises(ValueError, match="dim"):
        HTRoformer(**{**TINY, "time_channels": (8, 16, 24, 40)})


@pytest.mark.parametrize("kwargs", [dict(model_type="ht_roformer"), dict(model_type="bs_roformer", model_variation="ht_roformer")])
def test_get_model_from_config_selects_hybrid_model(kwargs):
    config = tiny_config(freqs_per_bands=[1000, 25], bridge_layers=[0, 2], time_channels=[8, 16, 24, 32],
                         time_strides=[8, 8, 16], flash_attn=True, ff_mult=4, time_kernel=16)
    model = get_model_from_config(config=config, **kwargs)
    assert isinstance(model, HTRoformer)
    assert model.bridge_layers == (0, 2)


def test_get_model_from_config_rejects_unknown_keys():
    with pytest.raises(ValueError, match="unsupported HTRoformer config keys"):
        get_model_from_config("ht_roformer", tiny_config(surprise=1))


def test_demix_track_uses_overlap_key_and_returns_named_stems():
    model = tiny_model()
    mix = torch.randn(2, 9000)
    with pytest.raises(ValueError, match="multiple of"):
        bad = tiny_config()
        bad.audio.chunk_size = 4000
        demix_track(bad, model, mix, "cpu")
    stems, _ = demix_track(tiny_config(), model, mix, "cpu")
    assert list(stems) == ["a", "b", "c"]
    assert all(stem.shape == (2, 9000) for stem in stems.values())


def _reference_whole_track(model, mix, chunk, overlap):
    """Straightforward chunking oracle: per-sample weights, no vectorised tricks."""
    total = mix.shape[-1]
    step = chunk // overlap
    fade = min(chunk // 10, chunk - step)
    starts = list(range(0, total - chunk + 1, step))
    if starts[-1] != total - chunk:
        starts.append(total - chunk)
    acc = torch.zeros(model.num_stems, 2, total)
    norm = torch.zeros(total)
    for start in starts:
        with torch.no_grad():
            out = model(mix[:, start:start + chunk].unsqueeze(0))[0]
        for i in range(chunk):
            w = 1.0
            if i < fade and start > 0:
                w = i / (fade - 1)
            if i >= chunk - fade and start + chunk < total:
                w = (chunk - 1 - i) / (fade - 1)
            acc[..., start + i] += out[..., i] * w
            norm[start + i] += w
    return acc / norm.clamp_min(1e-8)


def test_demix_track_uses_the_models_own_whole_track_chunking():
    model = tiny_model()
    chunk, total = 2048, 2048 * 3 + 700          # several chunks, last one flush (not on a step)
    mix = torch.randn(2, total)
    config = tiny_config()
    config.audio.chunk_size = chunk
    stems, _ = demix_track(config, model, mix, "cpu")
    expected = _reference_whole_track(model, mix, chunk, 2)
    assert list(stems) == ["a", "b", "c"]
    for index, name in enumerate(stems):
        assert stems[name].shape == (2, total)
        torch.testing.assert_close(torch.from_numpy(stems[name]), expected[index], atol=1e-5, rtol=1e-5)


def test_whole_track_shorter_than_one_chunk_is_zero_padded():
    model = tiny_model()
    config = tiny_config()
    config.audio.chunk_size = 2048
    stems, _ = demix_track(config, model, torch.randn(2, 900), "cpu")
    assert all(stem.shape == (2, 900) and abs(stem).max() > 0 for stem in stems.values())


def test_registry_entry():
    model = MODEL_REGISTRY.get(SLUG)
    assert model.variation == "ht_roformer"
    meta = checkpoint_metadata(SLUG)
    assert meta["license"] == "none-stated"
    assert all("717af2bab57222c354545bea8772961a4ade345b" in a["url"] for a in meta["artifacts"])
