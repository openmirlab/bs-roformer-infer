"""HTRoformer -- hybrid spectral/time-domain drum separator (independent implementation).

Written independently to load Sucial's published ``drumsep-ht-roformer`` weights; no
code from the author's repository is included (that repository states no licence), and
parameter names follow the published state_dict only so the weights load strictly.
A BS-RoFormer spectral branch (band split, axial time/frequency attention, per-stem
complex mask heads) runs beside a small time-domain convolutional U-Net; cross-attention
bridges after selected spectral layers let the two branches exchange information. Each
stem is ``istft(mask * STFT) + time-domain residual``, and the whole mixture is
standardised inside the model, so inference must not normalise the input again.

Reads: .bs_roformer.Attention, .bs_roformer.BandSplit, .bs_roformer.FeedForward,
.bs_roformer.MaskEstimator, .bs_roformer.RMSNorm,
.attend.Attend, rotary_embedding_torch.RotaryEmbedding, einops, torch
"""

from __future__ import annotations

import math
from functools import partial

import torch
import torch.nn.functional as F
from einops import rearrange, repeat
from rotary_embedding_torch import RotaryEmbedding
from torch import nn
from torch.nn import Module, ModuleList

from .attend import Attend
from .bs_roformer import (
    DEFAULT_FREQS_PER_BANDS,
    Attention,
    BandSplit,
    FeedForward,
    MaskEstimator,
    RMSNorm,
)

OUTPUT_MODES = ("sum", "spectral", "time")


class FullPrecisionRotary(RotaryEmbedding):
    """Rotary table whose rotation always runs in float32, even under autocast.

    The stock embedding derives its phases in the (possibly fp16) dtype of the queries,
    which costs accuracy; this model was published with float32 phases, so queries and
    keys are rotated in float32 (adjacent channel pairs share an angle) and cast back to
    their incoming dtype. The result keeps the input's memory layout, unlike the stock
    implementation, whose concatenation returns a dense copy; attention kernels round
    differently per layout, so that matters for matching the published outputs bit for bit.
    """

    def rotate_queries_or_keys(self, t, *args, **kwargs):
        with torch.autocast(device_type=t.device.type, enabled=False):
            positions = torch.arange(t.shape[-2], device=t.device, dtype=self.freqs.dtype)
            angles = (positions[:, None] * self.freqs[None]).repeat_interleave(2, dim=-1)
            full = t.float()
            even, odd = rearrange(full, '... (d r) -> r ... d', r=2)
            turned = rearrange(torch.stack((-odd, even), dim=0), 'r ... d -> ... (d r)')
            return (full * angles.cos() + turned * angles.sin()).to(t.dtype)


class DefaultDispatchAttend(Attend):
    """Attend that leaves scaled-dot-product kernel selection to PyTorch.

    The stock Attend pins non-A100 GPUs away from the flash kernel. The published model
    was produced with PyTorch's own per-call choice, and fp16 outputs differ slightly
    between kernels, so this model follows the same dispatch to reproduce it.
    """

    def flash_attn(self, q, k, v):
        return F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.)


def _tie_bias(linear: nn.Linear, bias: nn.Parameter | None) -> None:
    """Make a bias-free Linear use a bias Parameter owned (and shared) elsewhere."""
    if bias is not None:
        linear.bias = bias


def _adapt_attention(attn: Attention, *, qkv_bias, out_bias, flash, dropout) -> None:
    """Give a stock Attention this model's shared projection biases and attention kernel."""
    _tie_bias(attn.to_qkv, qkv_bias)
    _tie_bias(attn.to_out[0], out_bias)
    attn.attend = DefaultDispatchAttend(flash=flash, dropout=dropout)


class GatedConvBlock(Module):
    """Residual 1-D block: narrow dilated conv, 1x1 expansion, norm, then a value * sigmoid(gate) split."""

    def __init__(self, channels: int, dilation: int = 1):
        super().__init__()
        self.dconv_layers = nn.Sequential(
            nn.Conv1d(channels, channels // 4, 3, padding=dilation, dilation=dilation),
            nn.GroupNorm(1, channels // 4),
            nn.GELU(),
            nn.Conv1d(channels // 4, channels * 2, 1),
        )
        self.norm2 = nn.GroupNorm(1, channels * 2)
        self.res_scale = nn.Parameter(torch.ones(channels, 1))

    def forward(self, x):
        value, gate = self.norm2(self.dconv_layers(x)).chunk(2, dim=1)
        return x + self.res_scale * (value * gate.sigmoid())


class TimeEncoderStage(Module):
    """Strided conv (zero padded by half a kernel each side), norm, GELU, two gated blocks."""

    def __init__(self, in_channels: int, out_channels: int, stride: int, kernel: int):
        super().__init__()
        self.pad = kernel // 2
        self.conv = nn.Conv1d(in_channels, out_channels, kernel, stride=stride)
        self.norm = nn.GroupNorm(1, out_channels)
        self.dconv_layers = ModuleList([GatedConvBlock(out_channels, 1), GatedConvBlock(out_channels, 2)])

    def forward(self, x):
        x = F.gelu(self.norm(self.conv(F.pad(x, (self.pad, self.pad)))))
        for block in self.dconv_layers:
            x = block(x)
        return x


class TimeDecoderStage(Module):
    """Transposed conv trimmed to the skip's length, concat with the skip, 1x1 fuse, two gated blocks."""

    def __init__(self, in_channels: int, out_channels: int, stride: int, kernel: int):
        super().__init__()
        self.pad = kernel // 2
        self.conv_tr = nn.ConvTranspose1d(in_channels, out_channels, kernel, stride=stride)
        self.skip_proj = nn.Conv1d(out_channels * 2, out_channels, 1)
        self.norm = nn.GroupNorm(1, out_channels)
        self.dconv_layers = ModuleList([GatedConvBlock(out_channels, 1), GatedConvBlock(out_channels, 2)])

    def forward(self, x, skip):
        up = self.conv_tr(x)[..., self.pad:self.pad + skip.shape[-1]]
        x = F.gelu(self.norm(self.skip_proj(torch.cat((up, skip), dim=1))))
        for block in self.dconv_layers:
            x = block(x)
        return x


class AxialStack(Module):
    """Residual attention + feed-forward pairs over one axis (the state_dict layout of a Transformer).

    The residual sums put the freshly computed branch first, which fixes the memory layout of
    each result (dense) independent of how the input was strided; see DefaultDispatchAttend
    for why layouts matter when reproducing the published outputs.
    """

    def __init__(self, *, dim, depth, heads, dim_head, attn_dropout, ff_dropout, ff_mult, flash,
                 rotary_embed, qkv_bias, out_bias):
        super().__init__()
        self.layers = ModuleList([])
        for _ in range(depth):
            attn = Attention(dim=dim, heads=heads, dim_head=dim_head, dropout=attn_dropout,
                             rotary_embed=rotary_embed, flash=flash)
            _adapt_attention(attn, qkv_bias=qkv_bias, out_bias=out_bias, flash=flash, dropout=attn_dropout)
            self.layers.append(ModuleList([attn, FeedForward(dim=dim, mult=ff_mult, dropout=ff_dropout)]))

    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x)[0] + x
            x = ff(x) + x
        return x


class CrossAttention(Module):
    """Queries from one stream, keys and values from another, output scaled per channel."""

    def __init__(self, dim, *, heads, dim_head, dropout, flash, q_bias, kv_bias, out_bias):
        super().__init__()
        self.heads = heads
        inner = heads * dim_head
        self.norm = RMSNorm(dim)
        self.norm_ctx = RMSNorm(dim)
        self.q = nn.Linear(dim, inner, bias=False)
        self.kv = nn.Linear(dim, inner * 2, bias=False)
        self.out = nn.Linear(inner, dim, bias=False)
        _tie_bias(self.q, q_bias)
        _tie_bias(self.kv, kv_bias)
        _tie_bias(self.out, out_bias)
        self.scale = nn.Parameter(torch.ones(dim))
        self.attend = DefaultDispatchAttend(flash=flash, dropout=dropout)

    def forward(self, x, context):
        q = rearrange(self.q(self.norm(x)), 'b n (h d) -> b h n d', h=self.heads)
        k, v = rearrange(self.kv(self.norm_ctx(context)), 'b n (kv h d) -> kv b h n d', kv=2, h=self.heads)
        out = rearrange(self.attend(q, k, v), 'b h n d -> b n (h d)')
        return self.out(out) * self.scale


class CrossBridge(Module):
    """Time-branch self-attention block, then cross-attention in both directions between branches."""

    def __init__(self, dim, *, heads, dim_head, attn_dropout, ff_dropout, ff_mult, flash,
                 rotary_embed, qkv_bias, out_bias, q_bias, kv_bias):
        super().__init__()
        self.time_self_attn = Attention(
            dim, heads=heads, dim_head=dim_head, dropout=attn_dropout,
            rotary_embed=rotary_embed, flash=flash,
        )
        _adapt_attention(self.time_self_attn, qkv_bias=qkv_bias, out_bias=out_bias,
                         flash=flash, dropout=attn_dropout)
        self.time_self_ff = FeedForward(dim=dim, mult=ff_mult, dropout=ff_dropout)
        self.freq_to_time_proj = nn.Sequential(RMSNorm(dim), nn.Linear(dim, dim))
        cross_kwargs = dict(heads=heads, dim_head=dim_head, dropout=attn_dropout, flash=flash,
                            q_bias=q_bias, kv_bias=kv_bias, out_bias=out_bias)
        self.time_cross = CrossAttention(dim, **cross_kwargs)
        self.freq_cross = CrossAttention(dim, **cross_kwargs)

    def forward(self, x_time, x_freq):
        """x_time: (b, t, d); x_freq: (b, t, bands, d) -> updated pair of the same shapes."""
        t = x_time + self.time_self_attn(x_time)[0]
        t = t + self.time_self_ff(t)

        # the time stream attends to a band-averaged summary of the spectral stream
        summary = self.freq_to_time_proj(x_freq.mean(dim=2))
        x_time = t + self.time_cross(t, summary)

        # every band's time sequence attends to the (updated) time stream
        bands = x_freq.shape[2]
        per_band = rearrange(x_freq, 'b t f d -> (b f) t d')
        context = repeat(x_time, 'b t d -> (b f) t d', f=bands)
        per_band = per_band + self.freq_cross(per_band, context)
        x_freq = rearrange(per_band, '(b f) t d -> b t f d', f=bands)
        return x_time, x_freq


class HTRoformer(Module):
    """Hybrid spectral/time-domain RoFormer separator producing ``num_stems`` stems per chunk.

    Input is (batch, channels, length) with ``length`` a multiple of ``length_multiple``
    (the STFT hop, which must equal the product of the time-branch strides); the output
    is (batch, num_stems, channels, length).
    """

    def __init__(
        self,
        dim=256,
        *,
        depth=12,
        stereo=True,
        num_stems=6,
        heads=8,
        dim_head=64,
        time_transformer_depth=1,
        freq_transformer_depth=1,
        attn_dropout=0.,
        ff_dropout=0.,
        ff_mult=4,
        flash_attn=True,
        mask_estimator_depth=2,
        mlp_expansion_factor=4,
        use_shared_bias=True,
        freqs_per_bands: tuple[int, ...] = DEFAULT_FREQS_PER_BANDS,
        stft_n_fft=2048,
        stft_hop_length=1024,
        stft_win_length=2048,
        stft_normalized=False,
        bridge_layers: tuple[int, ...] = (0, 3, 6, 9),
        time_channels: tuple[int, ...] = (64, 128, 192, 256),
        time_strides: tuple[int, ...] = (8, 8, 16),
        time_kernel=16,
        output_mode="sum",
        standardize_eps=1e-5,
    ):
        super().__init__()
        if output_mode not in OUTPUT_MODES:
            raise ValueError(f"output_mode must be one of {OUTPUT_MODES}, got {output_mode!r}")
        if len(time_channels) != len(time_strides) + 1:
            raise ValueError("time_channels needs exactly one more entry than time_strides")
        if time_channels[-1] != dim:
            raise ValueError(f"the deepest time channel count ({time_channels[-1]}) must equal dim ({dim})")
        if time_kernel % 2:
            raise ValueError("time_kernel must be even")
        if any(not 0 <= index < depth for index in bridge_layers):
            raise ValueError(f"bridge_layers must index spectral layers 0..{depth - 1}")
        if stft_hop_length != math.prod(time_strides):
            raise ValueError(
                f"stft_hop_length ({stft_hop_length}) must equal the product of time_strides "
                f"({math.prod(time_strides)}) so both branches produce the same number of frames"
            )

        self.audio_channels = 2 if stereo else 1
        self.num_stems = num_stems
        self.output_mode = output_mode
        self.standardize_eps = standardize_eps
        self.bridge_layers = tuple(bridge_layers)
        self.length_multiple = stft_hop_length
        self.stft_kwargs = dict(
            n_fft=stft_n_fft,
            hop_length=stft_hop_length,
            win_length=stft_win_length,
            normalized=stft_normalized,
        )
        self.stft_window_fn = partial(torch.hann_window, stft_win_length)

        # Four biases shared across every attention projection of the same kind; the names
        # are the published state_dict keys.
        inner = heads * dim_head
        if use_shared_bias:
            self.linear_62_bias_0 = nn.Parameter(torch.ones(inner * 3))   # fused qkv
            self.linear_64_bias_0 = nn.Parameter(torch.ones(dim))         # attention output
            self.linear_78_bias_0 = nn.Parameter(torch.ones(inner))       # cross-attention q
            self.linear_79_bias_0 = nn.Parameter(torch.ones(inner * 2))   # cross-attention kv
            biases = dict(qkv_bias=self.linear_62_bias_0, out_bias=self.linear_64_bias_0,
                          q_bias=self.linear_78_bias_0, kv_bias=self.linear_79_bias_0)
        else:
            biases = dict(qkv_bias=None, out_bias=None, q_bias=None, kv_bias=None)

        # One rotary table serves both the time and the frequency axis.
        self.rotary_embed = FullPrecisionRotary(dim=dim_head)

        def axial_stack(stack_depth):
            return AxialStack(
                dim=dim, depth=stack_depth, heads=heads, dim_head=dim_head,
                attn_dropout=attn_dropout, ff_dropout=ff_dropout, ff_mult=ff_mult, flash=flash_attn,
                rotary_embed=self.rotary_embed, qkv_bias=biases["qkv_bias"], out_bias=biases["out_bias"],
            )

        self.layers = ModuleList([
            ModuleList([axial_stack(time_transformer_depth), axial_stack(freq_transformer_depth)])
            for _ in range(depth)
        ])
        self.cross_bridges = ModuleList([
            CrossBridge(dim, heads=heads, dim_head=dim_head, attn_dropout=attn_dropout,
                        ff_dropout=ff_dropout, ff_mult=ff_mult, flash=flash_attn,
                        rotary_embed=self.rotary_embed, **biases)
            for _ in self.bridge_layers
        ])

        n_bins = stft_n_fft // 2 + 1
        if sum(freqs_per_bands) != n_bins:
            raise ValueError(f"freqs_per_bands must sum to {n_bins}, got {sum(freqs_per_bands)}")
        dim_inputs = tuple(2 * f * self.audio_channels for f in freqs_per_bands)
        self.band_split = BandSplit(dim=dim, dim_inputs=dim_inputs)
        self.final_norm = RMSNorm(dim)
        self.mask_estimators = ModuleList([
            MaskEstimator(dim=dim, dim_inputs=dim_inputs, depth=mask_estimator_depth,
                          mlp_expansion_factor=mlp_expansion_factor)
            for _ in range(num_stems)
        ])

        # time-domain U-Net
        first = time_channels[0]
        self.time_input_conv = nn.Sequential(
            nn.Conv1d(self.audio_channels, first, 7, padding=3),
            nn.GroupNorm(1, first),
            nn.GELU(),
        )
        channel_pairs = list(zip(time_channels[:-1], time_channels[1:]))
        self.time_encoder = ModuleList([
            TimeEncoderStage(c_in, c_out, stride, time_kernel)
            for (c_in, c_out), stride in zip(channel_pairs, time_strides)
        ])
        self.time_decoder = ModuleList([
            TimeDecoderStage(c_out, c_in, stride, time_kernel)
            for (c_in, c_out), stride in reversed(list(zip(channel_pairs, time_strides)))
        ])
        self.time_output_conv = nn.Conv1d(first, num_stems * self.audio_channels, 7, padding=3)

    def forward(self, raw_audio):
        device = raw_audio.device
        if raw_audio.ndim == 2:
            raw_audio = rearrange(raw_audio, 'b t -> b 1 t')
        batch, channels, length = raw_audio.shape
        if channels != self.audio_channels:
            raise ValueError(f"expected {self.audio_channels} audio channels, got {channels}")
        if length % self.length_multiple:
            raise ValueError(
                f"chunk length must be a multiple of {self.length_multiple} samples, got {length}"
            )

        # The mixture is standardised as a whole; the time branch undoes it on output.
        mean = raw_audio.mean(dim=(1, 2), keepdim=True)
        std = raw_audio.var(dim=(1, 2), unbiased=False, keepdim=True).sqrt()
        standardized = (raw_audio - mean) / (std + self.standardize_eps)

        # STFT of the raw (unstandardised) audio feeds the spectral branch.
        window = self.stft_window_fn(device=device)
        spec = torch.stft(rearrange(raw_audio, 'b s t -> (b s) t'), **self.stft_kwargs,
                          window=window, return_complex=True)
        spec = rearrange(torch.view_as_real(spec), '(b s) f t c -> b s f t c', s=channels)
        spec = rearrange(spec, 'b s f t c -> b (f s) t c')       # channels merged into frequency

        # time branch down path
        hidden = self.time_input_conv(standardized)
        skips = [hidden]
        for stage in self.time_encoder:
            hidden = stage(hidden)
            skips.append(hidden)
        hidden = rearrange(hidden, 'b d t -> b t d')

        # spectral branch with bridges
        x = self.band_split(rearrange(spec, 'b f t c -> b t (f c)'))
        bridges = iter(self.cross_bridges)
        for index, (time_transformer, freq_transformer) in enumerate(self.layers):
            x = rearrange(x, 'b t f d -> b f t d')
            x, packed = _pack_rows(x)
            x = time_transformer(x)
            x = _unpack_rows(x, packed)
            x = rearrange(x, 'b f t d -> b t f d')
            x, packed = _pack_rows(x)
            x = freq_transformer(x)
            x = _unpack_rows(x, packed)
            if index in self.bridge_layers:
                hidden, x = next(bridges)(hidden, x)
        x = self.final_norm(x)

        # complex masks, one set per stem
        mask = torch.stack([estimator(x) for estimator in self.mask_estimators], dim=1)
        mask = rearrange(mask, 'b n t (f c) -> b n f t c', c=2)
        masked = torch.view_as_complex(rearrange(spec, 'b f t c -> b 1 f t c').contiguous()) \
            * torch.view_as_complex(mask.contiguous())

        # time branch up path -> per-stem residual in the original amplitude range
        hidden = rearrange(hidden, 'b t d -> b d t')
        for stage, skip in zip(self.time_decoder, reversed(skips[:-1])):
            hidden = stage(hidden, skip)
        residual = rearrange(self.time_output_conv(hidden), 'b (n s) t -> b n s t', n=self.num_stems)
        residual = residual * rearrange(std, 'b 1 1 -> b 1 1 1') + rearrange(mean, 'b 1 1 -> b 1 1 1')

        # masked spectrum back to audio
        masked = rearrange(masked, 'b n (f s) t -> (b n s) f t', s=self.audio_channels)
        spectral = torch.istft(masked, **self.stft_kwargs, window=window, return_complex=False, length=length)
        spectral = rearrange(spectral, '(b n s) t -> b n s t', b=batch, n=self.num_stems)

        if self.output_mode == "spectral":
            return spectral
        if self.output_mode == "time":
            return residual
        return spectral + residual


    def separate_track(self, mix, device, *, chunk_size, num_overlap):
        """Separate a whole (channels, samples) CPU tensor the way this model was published.

        Chunks start every ``chunk_size // num_overlap`` samples and the last one sits flush
        against the end (no padding of the signal's borders); a short input is zero-padded to
        one chunk. Chunks cross-fade linearly over ``min(chunk_size // 10, chunk_size - step)``
        samples on interior boundaries only, so the first and last chunk keep full weight at
        the track edges. Only the current chunk visits ``device``; sums stay on the CPU.
        Returns a float32 numpy array of shape (num_stems, channels, samples).
        """
        # run_folder hands over a transposed (interleaved) view; chunks are sliced from a dense
        # channel-major copy so the model sees the layout the published pipeline gave it.
        mix = mix.contiguous()
        total = mix.shape[-1]
        step = chunk_size // num_overlap
        fade = min(chunk_size // 10, chunk_size - step)
        starts = list(range(0, total - chunk_size + 1, step)) if total > chunk_size else [0]
        if total > chunk_size and starts[-1] != total - chunk_size:
            starts.append(total - chunk_size)
        padded = max(starts[-1] + chunk_size, total)
        if padded > total:
            mix = F.pad(mix, (0, padded - total))

        summed = torch.zeros(self.num_stems, mix.shape[0], padded)
        weight_sum = torch.zeros(padded)
        ramp = torch.linspace(0., 1., fade, device=device) if fade > 0 else None
        for start in starts:
            weight = torch.ones(chunk_size, device=device)
            if fade > 0 and start > 0:
                weight[:fade] = ramp
            if fade > 0 and start + chunk_size < padded:
                weight[-fade:] = ramp.flip(0)
            stems = self(mix[:, start:start + chunk_size].unsqueeze(0).to(device))[0]
            summed[..., start:start + chunk_size] += (stems.float() * weight).cpu()
            weight_sum[start:start + chunk_size] += weight.cpu()
        return (summed / weight_sum.clamp_min(1e-8))[..., :total].numpy()

def _pack_rows(x):
    """(b, a, c, d) -> ((b a), c, d) plus the leading shape needed to undo it.

    Plain ``reshape`` on purpose: a permuted input comes back as a strided view rather than
    a copy, as in the published model, and CPU linear kernels round differently per layout.
    """
    lead = x.shape[:2]
    return x.reshape(lead[0] * lead[1], *x.shape[2:]), lead


def _unpack_rows(x, lead):
    return x.reshape(*lead, *x.shape[1:])
