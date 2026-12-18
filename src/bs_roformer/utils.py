"""Model construction from config + chunked windowed inference (overlap-add demixing).

get_model_from_config filters a raw training-config dict down to the keys BSRoformer's
constructor actually accepts (training configs carry extra fields BSRoformer doesn't
take) and converts list-typed params back to the tuples the type hints require.
The hybrid drum architecture (HTRoformer) is built strictly: an unknown model key
raises instead of being dropped. Architecture-affecting inference params such as ``mlp_expansion_factor`` and
``mask_estimator_variant`` must stay in this allowlist so downloaded checkpoints
build the same tensor shapes they were trained with.
demix_track splits long mixtures into overlapping chunks, applies a linear
fade-in/out window per chunk to avoid audible seams at chunk boundaries, and
normalizes the result by the accumulated window weight -- this is what lets
inference run on audio far longer than a single forward pass could hold in memory.
A model that defines ``separate_track`` (HTRoformer) owns its chunking: demix_track hands it
the whole mixture, because that model's published pipeline places chunks differently (flush
last chunk, interior-only fades, no border padding) and only that reproduces its output.
Its autocast is scoped to CUDA explicitly: the old torch.cuda.amp.autocast() call
self-disabled off CUDA anyway, and keeping mixed precision away from the CPU and
MPS paths stops the device choice from quietly changing numerical output.

Reads: .bs_roformer.BSRoformer, .ht_roformer.HTRoformer, .mini_bs_roformer (lazy: MiniBSRoformer,
load_safetensors), torch, contextlib.nullcontext
"""

import time
from contextlib import nullcontext

import numpy as np
import torch
import sys
import torch.nn as nn


def load_checkpoint_state(path, *, map_location="cpu"):
    """Load published BS-RoFormer checkpoints with small compatibility cleanup.

    `.safetensors` files (Mini-BS-RoFormer) are read tensor-by-tensor to the CPU through
    the optional `safetensors` package; everything else is a pickled torch checkpoint."""
    if str(path).lower().endswith(".safetensors"):
        from .mini_bs_roformer import load_safetensors
        return load_safetensors(path)
    with torch.serialization.safe_globals([torch._C._nn.gelu]):
        state = torch.load(path, map_location=map_location)
    if isinstance(state, dict):
        # Full training checkpoints keep the weights one level down; unwrap them the way
        # upstream ZFTurbo MSST does (utils/model_utils.py), then drop torch.compile prefixes.
        for key in ("state", "state_dict", "model_state_dict"):
            if isinstance(state.get(key), dict):
                state = state[key]
        state.pop("_metadata", None)
        if any(k.startswith("_orig_mod.") for k in state):
            state = {k.removeprefix("_orig_mod."): v for k, v in state.items()}
    return state


# Every key an HTRoformer config may carry; anything else is rejected rather than dropped.
_HT_ROFORMER_KEYS = {
    'dim', 'depth', 'stereo', 'num_stems', 'heads', 'dim_head', 'time_transformer_depth',
    'freq_transformer_depth', 'attn_dropout', 'ff_dropout', 'ff_mult', 'flash_attn',
    'mask_estimator_depth', 'mlp_expansion_factor', 'use_shared_bias', 'freqs_per_bands',
    'stft_n_fft', 'stft_hop_length', 'stft_win_length', 'stft_normalized', 'bridge_layers',
    'time_channels', 'time_strides', 'time_kernel', 'output_mode', 'standardize_eps',
}
_HT_ROFORMER_TUPLE_KEYS = ('freqs_per_bands', 'bridge_layers', 'time_channels', 'time_strides')


def _build_ht_roformer(config):
    from .ht_roformer import HTRoformer
    model_config = dict(config.model)
    unknown = sorted(set(model_config) - _HT_ROFORMER_KEYS)
    if unknown:
        raise ValueError(f"unsupported HTRoformer config keys: {unknown}")
    for key in _HT_ROFORMER_TUPLE_KEYS:
        if key in model_config:
            model_config[key] = tuple(model_config[key])
    return HTRoformer(**model_config)


def get_model_from_config(model_type, config, *, model_variation=None):
    # The registry selects the hybrid architecture through variation = "ht_roformer";
    # a hand-written config can select it with model_type "ht_roformer" instead.
    if model_type == 'ht_roformer' or model_variation == 'ht_roformer':
        return _build_ht_roformer(config)
    if model_type == 'bs_roformer' and model_variation == "mini":
        from .mini_bs_roformer import MiniBSRoformer
        return MiniBSRoformer.from_config(dict(config.model))
    if model_type == 'bs_roformer':
        from . import BSRoformer
        model_config = dict(config.model)
        if model_variation in {"value_residual", "siamese"}:
            model_config.setdefault("backbone_variant", model_variation)
        elif model_variation is not None and "mask_estimator_variant" not in model_config:
            model_config["mask_estimator_variant"] = model_variation

        # Convert list to tuple for parameters that require tuple type hints
        tuple_params = ['multi_stft_resolutions_window_sizes', 'freqs_per_bands']
        for param in tuple_params:
            if param in model_config and isinstance(model_config[param], list):
                model_config[param] = tuple(model_config[param])

        # Filter out parameters not accepted by BSRoformer
        valid_params = {
            'dim', 'depth', 'stereo', 'num_stems', 'time_transformer_depth',
            'freq_transformer_depth', 'freqs_per_bands', 'freq_range', 'dim_head',
            'heads', 'attn_dropout', 'ff_dropout', 'flash_attn', 'num_residual_streams',
            'num_residual_fracs', 'dim_freqs_in', 'stft_n_fft', 'stft_hop_length',
            'stft_win_length', 'stft_normalized', 'zero_dc', 'stft_window_fn',
            'mask_estimator_depth', 'multi_stft_resolution_loss_weight',
            'multi_stft_resolutions_window_sizes', 'multi_stft_hop_size',
            'multi_stft_normalized', 'multi_stft_window_fn', 'mlp_expansion_factor',
            'mask_estimator_variant', 'backbone_variant',
        }
        model_config = {k: v for k, v in model_config.items() if k in valid_params}

        model = BSRoformer(**model_config)
    else:
        print('Unknown model: {}'.format(model_type))
        model = None

    return model


def get_windowing_array(window_size, fade_size, device):
    fadein = torch.linspace(0, 1, fade_size)
    fadeout = torch.linspace(1, 0, fade_size)
    window = torch.ones(window_size)
    window[-fade_size:] *= fadeout
    window[:fade_size] *= fadein
    return window.to(device)

# Model families with regions that deliberately run in fp32 inside autocast (e.g. fno.py);
# storing their Linear weights in fp16 would change those regions, so they are left alone.
_FP16_STORAGE_EXCLUDED_MODULES = ("fno", "hyperace", "hyperace_v1", "large_inst", "siamese", "ht_roformer")


# Row groups per Transformer input shape (rows, sequence, dim). Rows of a Transformer call are
# independent (attention and feed-forward never mix them), so running them in groups is exact
# math; whether it is also bit-exact depends on the kernels chosen for each group shape, so only
# counts measured to give identical outputs are listed. Measured on RTX 4090, torch 2.9.1+cu128
# (issue 11); other stacks run the same arithmetic but were not compared bit for bit.
# Unlisted shapes run ungrouped, exactly as before.
VERIFIED_ROW_GROUPS = {
    (62, 1151, 256): 3,   # SW default, time transformer
    (1151, 62, 256): 9,   # SW default, frequency transformer
    (90, 1722, 256): 12,  # leap-xe vocals, time transformer
    (1722, 90, 256): 11,  # leap-xe vocals, frequency transformer
}


def _row_grouped(transformer):
    """Instance forward for a Transformer that runs verified shapes in row groups."""
    original = transformer.forward

    def forward(x, value_residual=None):
        groups = VERIFIED_ROW_GROUPS.get(tuple(x.shape))
        if not groups:
            return original(x, value_residual=value_residual)
        outs, firsts = [], []
        for rows in torch.arange(x.shape[0]).chunk(groups):
            a, b = int(rows[0]), int(rows[-1]) + 1
            vr = None if value_residual is None else value_residual[a:b]
            out, first = original(x[a:b], value_residual=vr)
            outs.append(out)
            firsts.append(first)
        return torch.cat(outs), (None if firsts[0] is None else torch.cat(firsts))
    return forward


def prepare_model_for_inference(model, device):
    """Eval mode, frozen parameters and, on CUDA, verified row groups and fp16 Linear storage.

    demix_track runs the model under CUDA fp16 autocast, which casts every Linear weight
    to fp16 before use anyway; storing them in fp16 gives identical results with half the
    weight memory, and frozen parameters stop autocast from caching extra cast copies.
    Norm scales and other parameters stay fp32. Model families listed in
    _FP16_STORAGE_EXCLUDED_MODULES keep fp32 weights."""
    model.eval().requires_grad_(False)
    if torch.device(device).type != "cuda":
        return model
    _apply_row_groups(model)
    families = {type(m).__module__.rsplit(".", 1)[-1] for m in model.modules()}
    if families & set(_FP16_STORAGE_EXCLUDED_MODULES):
        return model
    for module in model.modules():
        if isinstance(module, nn.Linear):
            module.to(torch.float16)
    return model


def _apply_row_groups(model):
    from .bs_roformer import Transformer
    for module in model.modules():
        if isinstance(module, Transformer) and "forward" not in module.__dict__:
            module.forward = _row_grouped(module)


def chunk_geometry(config):
    """(chunk_size, num_overlap) from a loaded config, tolerating upstream layout differences."""
    # chunk_size moved between config sections across upstream config versions.
    if hasattr(config.inference, "chunk_size"):
        C = config.inference.chunk_size
    elif hasattr(config, "audio") and hasattr(config.audio, "chunk_size"):
        C = config.audio.chunk_size
    else:
        C = 588800  # default chunk size
    # the hybrid drum model's config names the overlap count `overlap` instead of `num_overlap`
    if hasattr(config.inference, "num_overlap"):
        N = config.inference.num_overlap
    else:
        N = config.inference.overlap
    return C, N


def _demix_with_model_chunking(config, separate_track, mix, device, chunk_size, num_overlap):
    """Whole-track path for model families that publish their own chunking (HTRoformer).

    Same conventions as the MSST path below: CUDA-only autocast, chunks sent to the device
    one at a time by the model, accumulation on the CPU, a dict of numpy arrays returned."""
    autocast = (
        torch.autocast(device_type="cuda")
        if torch.device(device).type == "cuda"
        else nullcontext()
    )
    with autocast, torch.no_grad():
        estimated_sources = separate_track(
            mix.cpu(), device, chunk_size=chunk_size, num_overlap=num_overlap
        )
    np.nan_to_num(estimated_sources, copy=False, nan=0.0)
    if config.training.target_instrument is None:
        return dict(zip(config.training.instruments, estimated_sources)), None
    return dict(zip([config.training.target_instrument], estimated_sources)), None


def _model_channels(model):
    core = getattr(model, "module", model)          # unwrap nn.DataParallel
    return getattr(core, "audio_channels", 2)


def demix_track(config, model, mix, device, first_chunk_time=None):
    """Separate a [channels, samples] mixture with overlap-add.

    Mono models (``stereo: false``) separate each input channel on its own and the
    results are stacked back, matching a per-channel run of upstream MSST, which only
    accepts mono input for such models. Identical channels (a mono file duplicated to
    stereo) are separated once."""
    if _model_channels(model) == 1 and mix.shape[0] > 1:
        if all(torch.equal(mix[0], mix[c]) for c in range(1, mix.shape[0])):
            single, first_chunk_time = demix_track(config, model, mix[:1], device, first_chunk_time)
            return {k: np.repeat(v, mix.shape[0], axis=0) for k, v in single.items()}, first_chunk_time
        parts = []
        for c in range(mix.shape[0]):
            out, first_chunk_time = demix_track(config, model, mix[c:c + 1], device, first_chunk_time)
            parts.append(out)
        return {k: np.concatenate([p[k] for p in parts], axis=0) for k in parts[0]}, first_chunk_time
    C, N = chunk_geometry(config)
    multiple = getattr(getattr(model, "module", model), "length_multiple", 1)
    if C % multiple:
        raise ValueError(f"chunk_size {C} must be a multiple of {multiple} for this model")
    # Model families that publish their own chunking leave the MSST path below:
    # Mini-BS-RoFormer owns the whole call (its own precision policy), HTRoformer supplies
    # only the chunk loop and shares the wrapper.
    whole_track = getattr(getattr(model, "module", model), "separate_whole_track", None)
    if whole_track is not None:
        return whole_track(config, mix, device, first_chunk_time)
    separate_track = getattr(getattr(model, "module", model), "separate_track", None)
    if separate_track is not None:
        return _demix_with_model_chunking(config, separate_track, mix, device, C, N)
    step = C // N
    fade_size = C // 10
    border = C - step

    if mix.shape[1] > 2 * border and border > 0:
        mix = nn.functional.pad(mix, (border, border), mode='reflect')

    windowing_array = get_windowing_array(C, fade_size, device)

    # Autocast is CUDA-only on purpose. The previous torch.cuda.amp.autocast()
    # already disabled itself off CUDA ("CUDA is not available. Disabling
    # autocast."), so scoping it explicitly is behaviour-identical -- and it keeps
    # fp16 from silently changing MPS or CPU output, which article 2 would require
    # to be an opt-in flag rather than a side effect of the device.
    autocast = (
        torch.autocast(device_type="cuda")
        if torch.device(device).type == "cuda"
        else nullcontext()
    )

    with autocast:
        with torch.no_grad():
            if config.training.target_instrument is not None:
                req_shape = (1, ) + tuple(mix.shape)
            else:
                req_shape = (len(config.training.instruments),) + tuple(mix.shape)

            # Whole-track tensors stay on the CPU, so GPU memory no longer grows with input
            # length; only the current chunk and its weighted output visit the device. The
            # weighted product is still computed on the device and the fp32 additions and the
            # final division are IEEE-exact on either device, so outputs are unchanged.
            mix = mix.cpu()
            result = torch.zeros(req_shape, dtype=torch.float32)
            counter = torch.zeros(mix.shape[-1], dtype=torch.float32)   # identical for every stem and channel

            i = 0
            total_length = mix.shape[1]
            num_chunks = (total_length + step - 1) // step

            if first_chunk_time is None:
                first_chunk = True
            else:
                first_chunk = False

            while i < total_length:
                part = mix[:, i:i + C]
                length = part.shape[-1]
                if length < C:
                    if length > C // 2 + 1:
                        part = nn.functional.pad(input=part, pad=(0, C - length), mode='reflect')
                    else:
                        part = nn.functional.pad(input=part, pad=(0, C - length, 0, 0), mode='constant', value=0)

                if first_chunk and i == 0:
                    chunk_start_time = time.time()

                x = model(part.unsqueeze(0).to(device))[0]

                window = windowing_array.clone()
                if i == 0:
                    window[:fade_size] = 1
                elif i + C >= total_length:
                    window[-fade_size:] = 1

                result[..., i:i+length] += (x[..., :length] * window[..., :length]).cpu()
                counter[i:i+length] += window[:length].cpu()
                i += step

                if first_chunk and i == step:
                    chunk_time = time.time() - chunk_start_time
                    first_chunk_time = chunk_time
                    estimated_total_time = chunk_time * num_chunks
                    print(f"Estimated total processing time for this track: {estimated_total_time:.2f} seconds")
                    first_chunk = False

                if first_chunk_time is not None and i > step:
                    chunks_processed = i // step
                    time_remaining = first_chunk_time * (num_chunks - chunks_processed)
                    sys.stdout.write(f"\rEstimated time remaining: {time_remaining:.2f} seconds")
                    sys.stdout.flush()

            print()
            result /= counter                      # in place: no second full-length copy on the host
            estimated_sources = result.numpy()
            np.nan_to_num(estimated_sources, copy=False, nan=0.0)

            if mix.shape[1] > 2 * border and border > 0:
                estimated_sources = estimated_sources[..., border:-border]

    if config.training.target_instrument is None:
        return {k: v for k, v in zip(config.training.instruments, estimated_sources)}, first_chunk_time
    else:
        return {k: v for k, v in zip([config.training.target_instrument], estimated_sources)}, first_chunk_time
