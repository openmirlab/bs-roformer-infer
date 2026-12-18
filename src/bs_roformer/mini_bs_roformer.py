"""Mini-BS-RoFormer (V2.5) -- independent inference implementation and checkpoint loader.

Loads the published HiDolen/koidn "Mini-BS-RoFormer-V2.5" weights (config.json +
model.safetensors) into a PyTorch model written for this package. It is an
independent implementation: the authors' reference code was read only as a behavioural
reference and used to check this model numerically on identical weights and audio, and
none of its text is reproduced here (that code is CC BY-NC 4.0; the weights carry the same
licence, while this loader is MIT). Parameter names deliberately equal the safetensors keys
so loading is strict; no existing BSRoformer block matches this design (GQA attention,
register tokens, learned time compression, probe pooling), so none are reused.
`safetensors` is an optional dependency (`pip install "bs-roformer-infer[mini]"`).

Reads: torch, json, ml_collections (config dict only), safetensors (lazy, optional)
"""

from __future__ import annotations

import json
import time
from contextlib import nullcontext
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

SAFETENSORS_HINT = (
    "Mini-BS-RoFormer checkpoints are .safetensors files and need the optional "
    "'safetensors' package: pip install \"bs-roformer-infer[mini]\" (or pip install safetensors)"
)

# The authors publish 44.1 kHz stereo four-stem models; these are the inference settings
# used when a config.json (which only records the training chunk) is loaded without the
# registry's settings: process one training chunk at a time with 50% overlap.
DEFAULT_STEMS = ("bass", "drums", "other", "vocals")
DEFAULT_NUM_OVERLAP = 2
MINI_VARIATION = "mini"   # registry `variation` value that selects this model family


def load_safetensors(path) -> dict[str, Tensor]:
    """Read a .safetensors file to CPU tensors, with an install hint if the package is missing."""
    try:
        from safetensors.torch import load_file
    except ImportError as exc:  # pragma: no cover - exercised via monkeypatch in tests
        raise ImportError(SAFETENSORS_HINT) from exc
    return load_file(str(path), device="cpu")


@dataclass(frozen=True)
class MiniBSRoformerConfig:
    """Architecture hyper-parameters, field-for-field with the published config.json."""

    hidden_size: int = 512
    num_hidden_layers: int = 6
    head_dim: int = 64
    num_attention_heads: int = 8
    num_key_value_heads: int = 4
    intermediate_size: int = 1024
    register_token_num: int = 4
    num_input_channels: int = 2
    num_stems: int = 4
    band_proj_size: int = 256
    time_conv_length: int = 4
    time_transformer_depth: int = 1
    freq_transformer_depth: int = 1
    freqs_per_bands: tuple = ()
    freqs_per_bands_out: tuple = ()
    stft_n_fft: int = 4096
    stft_n_fft_out: int = 2048
    stft_hop_length: int = 512
    rms_norm_eps: float = 1e-6
    rope_base: float = 10000.0
    wave_sample_rate: int = 44100
    wave_chunk_size: int = 352800

    def __post_init__(self):
        if len(self.freqs_per_bands) != len(self.freqs_per_bands_out):
            raise ValueError("freqs_per_bands and freqs_per_bands_out must have equal length")
        if sum(self.freqs_per_bands) != self.stft_n_fft // 2 + 1:
            raise ValueError("freqs_per_bands must sum to stft_n_fft // 2 + 1")
        if sum(self.freqs_per_bands_out) != self.stft_n_fft_out // 2 + 1:
            raise ValueError("freqs_per_bands_out must sum to stft_n_fft_out // 2 + 1")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("num_attention_heads must be a multiple of num_key_value_heads")
        if self.head_dim % 2:
            raise ValueError("head_dim must be even")

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "MiniBSRoformerConfig":
        """Build from a parsed config.json; unknown keys (transformers bookkeeping) are ignored."""
        known = {f.name for f in fields(cls)}
        kwargs = {k: raw[k] for k in known if k in raw}
        for key in ("freqs_per_bands", "freqs_per_bands_out"):
            kwargs[key] = tuple(kwargs[key])
        return cls(**kwargs)

    def to_model_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)}


# ---------------------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------------------

class ShiftedRMSNorm(nn.Module):
    """RMS norm whose learned gain is stored as an offset from one (`scale + 1`)."""

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.scale = nn.Parameter(torch.zeros(dim))

    def forward(self, x: Tensor) -> Tensor:
        gain = (self.scale + 1).to(x.dtype)
        return F.rms_norm(x, (self.dim,), gain, self.eps)


class GatedMLP(nn.Module):
    """SwiGLU feed-forward without biases."""

    def __init__(self, dim: int, hidden: int, out_dim: int | None = None):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden, bias=False)
        self.up_proj = nn.Linear(dim, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, dim if out_dim is None else out_dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


_HAS_GQA_FLAG = tuple(int(p) for p in torch.__version__.split("+")[0].split(".")[:2]) >= (2, 5)


def _attend(q: Tensor, k: Tensor, v: Tensor, scale: float) -> Tensor:
    """Non-causal scaled dot-product attention with fewer key/value heads than query heads."""
    if _HAS_GQA_FLAG:
        out = F.scaled_dot_product_attention(q, k, v, scale=scale, enable_gqa=True)
    else:  # torch < 2.5: expand the shared key/value heads explicitly
        groups = q.shape[1] // k.shape[1]
        k = k.repeat_interleave(groups, dim=1)
        v = v.repeat_interleave(groups, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, scale=scale)
    return out


def _split_heads(x: Tensor, head_dim: int) -> Tensor:
    b, n, _ = x.shape
    return x.view(b, n, -1, head_dim).transpose(1, 2)


def _rotate_halves(x: Tensor) -> Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class RotaryTable(nn.Module):
    """Half-split rotary angles for a run of integer positions, always computed in fp32."""

    def __init__(self, head_dim: int, base: float):
        super().__init__()
        inv = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv, persistent=False)

    def forward(self, length: int, like: Tensor) -> tuple[Tensor, Tensor]:
        with torch.autocast(device_type=like.device.type, enabled=False):
            pos = torch.arange(length, device=self.inv_freq.device).float()
            ang = pos[:, None] * self.inv_freq[None, :]
            ang = torch.cat((ang, ang), dim=-1)
            return ang.cos().to(like.dtype), ang.sin().to(like.dtype)


class SelfAttention(nn.Module):
    def __init__(self, dim: int, heads: int, kv_heads: int, head_dim: int):
        super().__init__()
        self.head_dim = head_dim
        self.q_proj = nn.Linear(dim, heads * head_dim, bias=False)
        self.k_proj = nn.Linear(dim, kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(dim, kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(heads * head_dim, dim, bias=False)

    def forward(self, x: Tensor, rope: tuple[Tensor, Tensor]) -> Tensor:
        cos, sin = rope
        q = _split_heads(self.q_proj(x), self.head_dim)
        k = _split_heads(self.k_proj(x), self.head_dim)
        v = _split_heads(self.v_proj(x), self.head_dim)
        q = q * cos + _rotate_halves(q) * sin
        k = k * cos + _rotate_halves(k) * sin
        out = _attend(q, k, v, self.head_dim ** -0.5)
        b, n = x.shape[:2]
        return self.o_proj(out.transpose(1, 2).reshape(b, n, -1))


class CrossAttention(nn.Module):
    """Attention whose queries come from a separate (probe) sequence; no positions."""

    def __init__(self, dim: int, heads: int, kv_heads: int, head_dim: int):
        super().__init__()
        self.head_dim = head_dim
        self.q_proj = nn.Linear(dim, heads * head_dim, bias=False)
        self.k_proj = nn.Linear(dim, kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(dim, kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(heads * head_dim, dim, bias=False)

    def forward(self, queries: Tensor, memory: Tensor) -> Tensor:
        q = _split_heads(self.q_proj(queries), self.head_dim)
        k = _split_heads(self.k_proj(memory), self.head_dim)
        v = _split_heads(self.v_proj(memory), self.head_dim)
        out = _attend(q, k, v, self.head_dim ** -0.5)
        b, n = queries.shape[:2]
        return self.o_proj(out.transpose(1, 2).reshape(b, n, -1))


class EncoderLayer(nn.Module):
    """Pre-norm attention + SwiGLU block with residual connections."""

    def __init__(self, cfg: MiniBSRoformerConfig):
        super().__init__()
        self.self_attn = SelfAttention(
            cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        )
        self.mlp = GatedMLP(cfg.hidden_size, cfg.intermediate_size)
        self.input_layernorm = ShiftedRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.post_attention_layernorm = ShiftedRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)

    def forward(self, x: Tensor, rope: tuple[Tensor, Tensor]) -> Tensor:
        x = x + self.self_attn(self.input_layernorm(x), rope)
        return x + self.mlp(self.post_attention_layernorm(x))


class AxialStage(nn.Module):
    """A stack of layers applied along one axis of a (batch, time, band, dim) tensor."""

    def __init__(self, cfg: MiniBSRoformerConfig, depth: int, along_time: bool):
        super().__init__()
        self.layers = nn.ModuleList(EncoderLayer(cfg) for _ in range(depth))
        self.along_time = along_time

    def forward(self, x: Tensor, rope: tuple[Tensor, Tensor]) -> Tensor:
        if self.along_time:
            x = x.transpose(1, 2)
        b, outer, inner, d = x.shape
        x = x.reshape(b * outer, inner, d)
        for layer in self.layers:
            x = layer(x, rope)
        x = x.reshape(b, outer, inner, d)
        return x.transpose(1, 2) if self.along_time else x


class BandProjection(nn.Module):
    """Per-band RMS norm + linear projection of the packed STFT features."""

    def __init__(self, cfg: MiniBSRoformerConfig):
        super().__init__()
        self.widths = tuple(2 * f * cfg.num_input_channels for f in cfg.freqs_per_bands)
        self.to_features = nn.ModuleList(
            nn.Sequential(
                ShiftedRMSNorm(w, cfg.rms_norm_eps),
                nn.Linear(w, cfg.band_proj_size, bias=False),
            )
            for w in self.widths
        )

    def forward(self, x: Tensor) -> Tensor:
        parts = x.split(self.widths, dim=-1)
        return torch.stack([fn(p) for fn, p in zip(self.to_features, parts)], dim=-2)


class BandMasks(nn.Module):
    """Per-band mask head: a linear mask times a sigmoid gate shared by each real/imag pair."""

    def __init__(self, cfg: MiniBSRoformerConfig):
        super().__init__()
        widths = [f * cfg.num_input_channels * 2 for f in cfg.freqs_per_bands_out]
        self.to_freq_mlps = nn.ModuleList(nn.Linear(cfg.band_proj_size, w, bias=False) for w in widths)
        self.to_gate_mlps = nn.ModuleList(nn.Linear(cfg.band_proj_size, w // 2, bias=False) for w in widths)

    def forward(self, x: Tensor) -> Tensor:
        outs = []
        for band, freq_fn, gate_fn in zip(x.unbind(dim=-2), self.to_freq_mlps, self.to_gate_mlps):
            gate = gate_fn(band).repeat_interleave(2, dim=-1)
            outs.append(freq_fn(band) * torch.sigmoid(gate))
        return torch.cat(outs, dim=-1)


class Encoder(nn.Module):
    """Axial time/band transformer stack with a learned register-token block and final norm."""

    def __init__(self, cfg: MiniBSRoformerConfig):
        super().__init__()
        self.registers = cfg.register_token_num
        self.rotary = RotaryTable(cfg.head_dim, cfg.rope_base)
        self.layers = nn.ModuleList(
            nn.ModuleList([
                AxialStage(cfg, cfg.time_transformer_depth, along_time=True),
                AxialStage(cfg, cfg.freq_transformer_depth, along_time=False),
            ])
            for _ in range(cfg.num_hidden_layers)
        )
        self.final_norm = ShiftedRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        r = cfg.register_token_num
        self.register_tokens = nn.Parameter(torch.zeros(r, r, cfg.hidden_size))

    def _padded_rope(self, length: int, like: Tensor) -> tuple[Tensor, Tensor]:
        cos, sin = self.rotary(length, like)
        # register slots carry no position: identity rotation
        return F.pad(cos, (0, 0, 0, self.registers), value=1.0), F.pad(sin, (0, 0, 0, self.registers), value=0.0)

    def forward(self, x: Tensor) -> Tensor:
        _, t, n, _ = x.shape
        r = self.registers
        rope_time = self._padded_rope(t, x)
        rope_band = self._padded_rope(n, x)
        # grow both axes by r slots; the corner block holds the learned register tokens
        x = F.pad(x, (0, 0, 0, r, 0, r))
        x[:, t:, n:, :] = self.register_tokens
        for time_stage, band_stage in self.layers:
            x = time_stage(x, rope_time)
            x = band_stage(x, rope_band)
        return self.final_norm(x[:, :t, :n, :])


class ProbePooling(nn.Module):
    """Pool a sequence with learned probe queries: cross-attention, then a gated MLP."""

    def __init__(self, cfg: MiniBSRoformerConfig, num_probes: int):
        super().__init__()
        self.attn = CrossAttention(
            cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        )
        self.mlp_layernorm = ShiftedRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = GatedMLP(cfg.hidden_size, cfg.intermediate_size)
        self.probe = nn.Parameter(torch.zeros(num_probes, cfg.hidden_size))

    def forward(self, seq: Tensor) -> Tensor:
        probes = self.probe.unsqueeze(0).expand(seq.shape[0], -1, -1)
        pooled = self.attn(probes, seq)
        return pooled + self.mlp(self.mlp_layernorm(pooled))


class MaskBackbone(nn.Module):
    """Band projection, learned time compression, the encoder, and the mask decoder."""

    def __init__(self, cfg: MiniBSRoformerConfig):
        super().__init__()
        c = cfg.time_conv_length
        self.compress = c
        self.band_split = BandProjection(cfg)
        self.time_conv_norm = ShiftedRMSNorm(cfg.band_proj_size, cfg.rms_norm_eps)
        self.time_conv = GatedMLP(cfg.band_proj_size * c, cfg.hidden_size * c, out_dim=cfg.hidden_size)
        self.time_deconv = GatedMLP(cfg.hidden_size, cfg.hidden_size * c, out_dim=cfg.band_proj_size * c)
        self.time_deconv_norm = ShiftedRMSNorm(cfg.band_proj_size, cfg.rms_norm_eps)
        self.encoder = Encoder(cfg)
        self.mask_estimator = BandMasks(cfg)

    def encode(self, x: Tensor) -> tuple[Tensor, int]:
        h = self.band_split(x)                                   # (b, t, bands, d)
        t_in = h.shape[1]
        c = self.compress
        pad = (-t_in) % c
        if pad:
            h = F.pad(h, (0, 0, 0, 0, 0, pad))
        h = self.time_conv_norm(h)
        b, tp, n, d = h.shape
        h = h.reshape(b, tp // c, c, n, d).permute(0, 1, 3, 4, 2).reshape(b, tp // c, n, d * c)
        return self.encoder(self.time_conv(h)), t_in

    def decode(self, h: Tensor, t_in: int) -> Tensor:
        """h: (batch, stems, t_compressed, bands, hidden) -> (batch, stems, t, packed_freq)."""
        b, s, t, n, _ = h.shape
        c = self.compress
        h = self.time_deconv(h.reshape(b * s, t, n, -1))
        h = h.reshape(b * s, t, n, -1, c).permute(0, 1, 4, 2, 3).reshape(b * s, t * c, n, -1)
        h = self.time_deconv_norm(h)[:, :t_in]
        return self.mask_estimator(h).reshape(b, s, t_in, -1)


class StemMasker(nn.Module):
    """Spectrogram features in, one packed complex mask per stem out."""

    def __init__(self, cfg: MiniBSRoformerConfig):
        super().__init__()
        self.mask_model = MaskBackbone(cfg)
        self.freq_pooling = ProbePooling(cfg, 1)
        self.time_pooling = ProbePooling(cfg, cfg.num_stems)

    def forward(self, x: Tensor) -> Tensor:
        compute = next(self.parameters()).dtype
        in_dtype = x.dtype
        h, t_in = self.mask_model.encode(x.to(compute))
        b, t, n, d = h.shape
        # stem identity is read from the encoder output (no gradient flows into the encoder)
        per_frame = self.freq_pooling(h.detach().reshape(b * t, n, d))[:, 0].reshape(b, t, d)
        stems = self.time_pooling(per_frame)                       # (b, stems, d)
        h = h[:, None] + stems[:, :, None, None, :]
        return self.mask_model.decode(h, t_in).to(in_dtype)


class MiniBSRoformer(nn.Module):
    """Waveform separator: (batch, channels, samples) -> (batch, stems, channels, samples)."""

    def __init__(self, cfg: MiniBSRoformerConfig | None = None, **kwargs):
        super().__init__()
        if cfg is None:
            cfg = MiniBSRoformerConfig.from_mapping(kwargs)
        self.cfg = cfg
        self.freq_domain_model = StemMasker(cfg)
        self.register_buffer("stft_window", torch.hann_window(cfg.stft_n_fft), persistent=False)
        self.register_buffer("stft_out_window", torch.hann_window(cfg.stft_n_fft_out), persistent=False)

    @classmethod
    def from_config(cls, model_config: Mapping[str, Any]) -> "MiniBSRoformer":
        return cls(MiniBSRoformerConfig.from_mapping(dict(model_config)))

    def _spectra(self, wave: Tensor, n_fft: int, window: Tensor) -> Tensor:
        return torch.stft(
            wave, n_fft=n_fft, hop_length=self.cfg.stft_hop_length, win_length=n_fft,
            window=window, normalized=False, return_complex=True,
        )

    def forward(self, audio: Tensor) -> Tensor:
        b, c, samples = audio.shape
        dtype = audio.dtype
        with torch.autocast(device_type=audio.device.type, enabled=False):
            flat = audio.to(torch.float32).reshape(b * c, samples)
            wide = torch.view_as_real(self._spectra(flat, self.cfg.stft_n_fft, self.stft_window))
            # (b*c, f, t, 2) -> (b, t, f*c*2)
            feats = wide.reshape(b, c, *wide.shape[1:]).permute(0, 3, 2, 1, 4).reshape(b, wide.shape[2], -1)
            feats = feats.to(dtype)
            mix = self._spectra(flat, self.cfg.stft_n_fft_out, self.stft_out_window)
            mix = mix.reshape(b, 1, c, *mix.shape[1:])            # (b, 1, c, f, t)

        mask = self.freq_domain_model(feats)                       # (b, s, t, f*c*2)
        s, t = mask.shape[1], mask.shape[2]
        f = mix.shape[3]
        mask = mask.reshape(b, s, t, f, c, 2).permute(0, 1, 4, 3, 2, 5)
        mask = torch.view_as_complex(mask.to(torch.float32).contiguous())

        with torch.autocast(device_type=audio.device.type, enabled=False):
            masked = (mix * mask).to(torch.complex64).reshape(b * s * c, f, t)
            wave = torch.istft(
                masked, n_fft=self.cfg.stft_n_fft_out, hop_length=self.cfg.stft_hop_length,
                win_length=self.cfg.stft_n_fft_out, window=self.stft_out_window,
                normalized=False, return_complex=False, length=samples,
            )
        return wave.reshape(b, s, c, samples)

    @torch.no_grad()
    def separate_whole_track(self, config, mix: Tensor, device, first_chunk_time=None):
        """Whole-track separation with this model family's own chunking; returns (stems, chunk_time).

        The stem embeddings are pooled over a whole chunk, so output depends on where chunks
        start. The authors' scheme is therefore followed rather than the generic overlap-add
        of `demix_track`: chunk = the configured chunk, hop = chunk // num_overlap (half a
        chunk by default), the tail zero-padded to a whole number of hops, a window that is
        zero for `gap_size` samples at each edge and fades linearly over chunk // 10, and a
        weight-normalised sum. Chunks visit the device one at a time; sums stay on the CPU.
        """
        chunk = int(config.inference.chunk_size)
        hop = chunk // int(config.inference.num_overlap)
        gap = int(getattr(config.inference, "gap_size", 0))
        fade = chunk // 10
        length = mix.shape[-1]
        count = -(-max(length - chunk, 0) // hop) + 1
        total = (count - 1) * hop + chunk

        window = torch.ones(chunk - 2 * gap)
        window[:fade] = torch.linspace(0, 1, fade)
        window[-fade:] = torch.linspace(1, 0, fade)
        window = F.pad(window, (gap, gap))

        padded = F.pad(mix.cpu().float().contiguous(), (0, total - length)).contiguous()  # layout-independent
        stems = torch.zeros(self.cfg.num_stems, padded.shape[0], total)
        weight = torch.zeros(total)
        # fp16 autocast only for fp32-parameter models on CUDA; a model already converted to
        # bf16 (the authors' precision) runs as it is
        use_amp = torch.device(device).type == "cuda" and next(self.parameters()).dtype == torch.float32
        amp = torch.autocast(device_type="cuda") if use_amp else nullcontext()
        chunk_time = first_chunk_time
        with amp:
            for i in range(count):
                start = i * hop
                tick = time.time()
                out = self(padded[None, :, start:start + chunk].to(device))[0].float().cpu()
                if chunk_time is None:
                    chunk_time = time.time() - tick
                stems[..., start:start + chunk] += out * window
                weight[start:start + chunk] += window
        result = (stems / weight.clamp_min(1e-8))[..., :length].numpy()
        np.nan_to_num(result, copy=False, nan=0.0)
        names = list(config.training.instruments)
        return dict(zip(names, result)), chunk_time


# ---------------------------------------------------------------------------------------
# Loading and package integration
# ---------------------------------------------------------------------------------------

def is_mini_config_path(path) -> bool:
    return path is not None and Path(path).suffix.lower() == ".json"


def load_mini_config(config_path, inference: Mapping[str, Any] | None = None):
    """Turn the published config.json into the ConfigDict shape `demix_track` consumes.

    `inference` (from the registry entry) may override chunk_size, num_overlap and
    instruments; otherwise one training chunk with 50% overlap and the authors' stem order.
    """
    from ml_collections import ConfigDict

    raw = json.loads(Path(config_path).read_text(encoding="utf-8"))
    arch = MiniBSRoformerConfig.from_mapping(raw)
    inference = dict(inference or {})
    return ConfigDict({
        "audio": {"sample_rate": arch.wave_sample_rate, "chunk_size": int(inference.get("chunk_size", arch.wave_chunk_size))},
        "model": arch.to_model_dict(),
        "training": {
            "instruments": list(inference.get("instruments", DEFAULT_STEMS))[: arch.num_stems],
            "target_instrument": None,
        },
        "inference": {
            "chunk_size": int(inference.get("chunk_size", arch.wave_chunk_size)),
            "num_overlap": int(inference.get("num_overlap", DEFAULT_NUM_OVERLAP)),
        },
    })


def load_mini_model(config_path, weights_path, *, dtype=torch.float32, inference=None) -> tuple[MiniBSRoformer, Any]:
    """Build the model from config.json and strict-load a .safetensors file; returns (model, config)."""
    config = load_mini_config(config_path, inference)
    model = MiniBSRoformer.from_config(config.model)
    model.load_state_dict(load_safetensors(weights_path), strict=True)
    return model.to(dtype).eval(), config


__all__ = [
    "MiniBSRoformer", "MiniBSRoformerConfig", "load_mini_config", "load_mini_model",
    "load_safetensors", "is_mini_config_path", "SAFETENSORS_HINT", "MINI_VARIATION",
]
