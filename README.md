# BS-RoFormer-Infer

> **Current installation:** `pip install "bs-roformer-infer @ git+https://github.com/openmirlab/bs-roformer-infer.git"`
> OpenMIRLab no longer publishes new versions to PyPI. Any existing PyPI releases are historical snapshots.

**Production-ready, inference-only toolkit for Band-Split RoPE Transformer audio source separation**

BS-RoFormer-Infer provides a clean, lightweight API for running music source separation inference using Band-Split RoFormer models with automatic checkpoint management.

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## Why This Exists

BS-RoFormer (Band-Split RoPE Transformer) is a strong architecture for music
source separation, introduced by Lu, Wang, Kong, and Hung (2023). The
reference implementation, [lucidrains/BS-RoFormer](https://github.com/lucidrains/BS-RoFormer),
provides the model architecture only -- no checkpoint management, no CLI, no
packaging for downstream use. Trained checkpoints are typically distributed
through [python-audio-separator](https://github.com/nomadkaraoke/python-audio-separator)
(which pulls in the full Ultimate Vocal Remover GUI stack) or through
individual community members' personal Hugging Face/Google Drive accounts --
hosts that can and do vanish without warning. This project's own history
includes exactly that: the original `jarredou` Hugging Face account behind
the default BS-RoFormer-SW checkpoint was deleted (discovered 2026-06), and
9 of the other 10 registry models' fallback URLs (the dead upstream
`TRvlvr/model_repo` GitHub repo) were found 404ing in a 2026-07-12 audit.

BS-RoFormer-Infer reprovides the architecture as a clean, pip-installable,
inference-only package: no training code, no GUI dependency, a versioned
model registry that can be repointed at a new host by editing one TOML file
(no code change), and sha256-verified auto-download so a corrupted or
tampered checkpoint is never silently loaded.

---

## Acknowledgments

This project builds upon the excellent work of several open-source projects:

- **[BS-RoFormer](https://github.com/lucidrains/BS-RoFormer)** by Phil Wang (lucidrains) -- Clean PyTorch implementation of the Band-Split RoPE Transformer architecture
- **[python-audio-separator](https://github.com/nomadkaraoke/python-audio-separator)** by Andrew Beveridge (nomadkaraoke) -- Pre-trained checkpoints and model configurations
- **Original Research** -- Wei-Tsung Lu, Ju-Chiang Wang, Qiuqiang Kong, and Yun-Ning Hung for the Band-Split RoPE Transformer paper
- **[Politrees/UVR_resources](https://huggingface.co/Politrees/UVR_resources)** on Hugging Face -- mirror host for legacy registry checkpoints after the TRvlvr source went dead (see [Model Weights](#what-this-project-will-never-bundle))
- **[anvuew/dereverb_bs_roformer](https://huggingface.co/anvuew/dereverb_bs_roformer)** on Hugging Face -- author-hosted config for the De-Reverb model
- **[enerjazzer/BS-ROFO-SW-Fixed](https://huggingface.co/enerjazzer/BS-ROFO-SW-Fixed)** on Hugging Face -- current host for the default BS-RoFormer-SW checkpoint, after the original jarredou account was deleted

## Citation

If you use BS-RoFormer-Infer in your research, please cite the original paper:

```bibtex
@inproceedings{lu2024music,
    title     = {Music Source Separation with Band-Split RoPE Transformer},
    author    = {Lu, Wei-Tsung and Wang, Ju-Chiang and Kong, Qiuqiang and Hung, Yun-Ning},
    booktitle = {ICASSP 2024 - 2024 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
    pages     = {481--485},
    year      = {2024},
    publisher = {IEEE},
    doi       = {10.1109/ICASSP48485.2024.10446843}
}
```

Also available as a preprint: [arXiv:2309.02612](https://arxiv.org/abs/2309.02612).

---

## Features

- **Inference Only**: Lightweight package focused on production inference
- **Auto-Download**: the default model is fetched on first use and sha256-verified against recorded checksums
- **CLI Tools**: `bs-roformer-infer` and `bs-roformer-download` commands
- **Python API**: Clean programmatic interface
- **Model Registry**: Easy model discovery with search and category filtering

## Scope

**In scope**: inference (forward pass) with the BS-RoFormer architecture; a
35-entry registry spanning multi-stem, 53-stem mega, four-stem, vocals, karaoke,
instrumental, and de-reverb
checkpoints; automatic, manual, and configurable-directory checkpoint
management with sha256 verification; a standalone download CLI.

**Out of scope, forever**:
- Training or fine-tuning code -- this package only ever runs a forward pass.
- The Ultimate Vocal Remover GUI itself, or any GUI.
- Bundling or committing checkpoint bytes to this repository's git history
  (see [What This Project Will NEVER Bundle](#what-this-project-will-never-bundle)).

---

## Install

```bash
# Using pip
pip install "bs-roformer-infer @ git+https://github.com/openmirlab/bs-roformer-infer.git"

# Using UV (recommended)
uv pip install "bs-roformer-infer @ git+https://github.com/openmirlab/bs-roformer-infer.git"

# Mini-BS-RoFormer checkpoints are .safetensors files: add the optional extra
pip install "bs-roformer-infer[mini] @ git+https://github.com/openmirlab/bs-roformer-infer.git"
```

## Quick Start

```bash
# First run auto-downloads the recommended BS-RoFormer-SW model (~700 MB,
# sha256-verified) into ~/.cache/bs-roformer-infer/ -- no separate download step needed
bs-roformer-infer --input_folder ./songs --store_dir ./outputs
```

Every WAV inside `input_folder` produces separated stems (vocals, drums, bass, guitar, piano, other) plus `*_instrumental.wav`. Explicit `--config_path`/`--model_path` arguments still work and skip auto-resolution entirely.

---

## Devices

```python
from bs_roformer import BSRoformerSession

with BSRoformerSession(device="cuda") as session:
    session.infer("songs/", store_dir="stems/")
```

```bash
bs-roformer-infer --input_folder songs --device cuda
```

`device` accepts `None` (legacy default), `auto`, `cpu`, `cuda`, or `cuda:N`.
Legacy `None` and explicit `auto` select CUDA when available, otherwise CPU.
An explicitly requested accelerator that is unavailable raises rather than
being silently downgraded.

This package is Torch/CUDA/CPU only. Apple Silicon (MPS) and MLX support were
removed before release (org decision 2026-09-14, out of scope for openmirlab);
`device="mps"` raises a clear `ValueError` naming why.

## Memory

GPU memory does not grow with input length. Each chunk is moved to the GPU on
its own, and its weighted output is accumulated on the CPU. On CUDA the
standard BS-RoFormer models also store their Linear weights in fp16, the
precision autocast already casts them to, and freeze their parameters so
autocast keeps no cached weight copies. Outputs are bit-identical to the
previous behaviour.

Measured with the default SW model on an RTX 4090 (torch 2.9.1+cu128):

| Input length | Peak GPU memory before | Peak GPU memory now |
|---|---:|---:|
| 5 minutes | 4.29 GB | 2.15 GB |
| 30 minutes | 13.26 GB | 2.15 GB |

Host RAM still grows with length, because the separated stems are returned in
memory: about 11.7 GB at 30 minutes for six stems. Model families with
deliberately fp32 regions (FNO, HyperACE, Large-Inst, Siamese, HT-RoFormer) keep fp32 weights.

Inside each chunk, the time and frequency transformers process rows that never
interact (one band, or one frame, per row). For input shapes listed in
`VERIFIED_ROW_GROUPS`, those rows run in smaller groups. That lowers the peak
and, on the tested GPU, is also faster. A shape is listed only after measuring
that its group count gives bit-identical results; unlisted shapes run as
before. Measured on a 270-second song (RTX 4090, torch 2.9.1+cu128), median of
three interleaved runs:

| Model | Peak GPU memory | Time |
|---|---:|---:|
| SW (default) | 2.15 → 1.28 GB | 12.1 → 9.6 s |
| leap-xe vocals | 3.94 → 1.72 GB | 20.5 → 14.3 s |

## Lifecycle

`BSRoformerSession.release()` permits a later reload, while `close()` is terminal.
Loading and `cache_info()` use the same checkpoint resolver; its package-owned
`config/checkpoints.toml` remains the authoritative URL/integrity metadata.
Legacy JSON files remain only as transition compatibility fixtures and are not
read by production registry/download resolution.

## Explicit lifecycle API

For applications that need controlled model lifetime, use `BSRoformerSession`:

```python
from bs_roformer import BSRoformerSession
with BSRoformerSession() as session:
    session.infer("input_folder", store_dir="outputs")
```

`load()` downloads and verifies weights, `infer()` requires a ready session,
`release()` frees memory while retaining the disk cache, and `cache_info()`
reports the selected checkpoint. Existing CLI and downloader entry points remain
available and lazy. Checkpoint URLs and SHA-256 metadata live in the package-owned
`config/checkpoints.toml` and can be overridden with explicit paths or metadata.

## OpenMIRLab inference contract

This package is inference-only. The public clean facade exposes an explicit lifecycle session (`load`, ready-only `infer`, `release`, `close`, `status`, `cache_info`, and context-manager support) while retaining the legacy one-shot API for compatibility. Checkpoint URLs and integrity metadata are package-owned in `config/checkpoints.toml`; callers may provide a generic checkpoint override without changing package code.

## Python API

```python
from ml_collections import ConfigDict
import torch
import yaml
from bs_roformer import DEFAULT_MODEL, ensure_model_assets, get_model_from_config
from bs_roformer.inference import SafeLoaderWithTuple

# Resolves local copies, or downloads (sha256-verified) on first use
ckpt_path, config_path = ensure_model_assets(DEFAULT_MODEL)

with open(config_path) as f:
    config = ConfigDict(yaml.load(f, Loader=SafeLoaderWithTuple))
model = get_model_from_config("bs_roformer", config)
model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
```

## Recommended Model

**BS-RoFormer-SW** (`roformer-model-bs-roformer-sw-by-jarredou`) is the recommended default model for audio source separation. It supports **6-stem separation** (vocals, drums, bass, guitar, piano, other). The slug preserves the historical jarredou release name; we have not verified who trained the weights. The [current checkpoint mirror](https://huggingface.co/enerjazzer/BS-ROFO-SW-Fixed) labels their license **unknown**, and the [ONNX export's model card](https://huggingface.co/elicwhite/bs-roformer-sw-6stem-onnx) says the rehoster did not train them and has no trainer provenance. The architecture and conversion code licenses do not establish a license for these pretrained weights. Do not treat this package's MIT code license as a grant for commercial use of this checkpoint.

The real-weight regression in `tests/test_original_default_golden.py` compares
the complete six-stem FP32 and CUDA-autocast output with pristine
`lucidrains/BS-RoFormer@93a07dd`, using the SHA-256-pinned default checkpoint
and config. A separate 13.4-second fixture verifies all seven public-session
WAV outputs, including the derived instrumental stem, across the default
chunk boundary. This second fixture records this package's existing session
pipeline; upstream provides the model architecture, not that wrapper. Run
`pytest -m realweights` with the official assets cached and the recorded
Torch/CUDA profile to execute the real model tests. Hosted CPU CI validates
fixture metadata; no checkpoint bytes are committed.

```python
from bs_roformer import DEFAULT_MODEL
print(DEFAULT_MODEL)  # "roformer-model-bs-roformer-sw-by-jarredou"
```

## Available Models

| Model | Category | Description |
|-------|----------|-------------|
| **`roformer-model-bs-roformer-sw-by-jarredou`** | multi-stem | **Recommended** - 6-stem separation (vocals, drums, bass, guitar, piano, other) |
| `roformer-model-bs-roformer-mvsep-mega-53-stems` | mega-stem | MVSep Mega 53-stem model by ZFTurbo; memory-heavy, upstream recommends at least 16GB VRAM |
| `roformer-model-bs-roformer-musdb18hq-by-zfturbo` | four-stem | MUSDB18HQ 4-stem model from ZFTurbo's v1.0.12 release |
| `roformer-model-bs-roformer-mini-v2-5-46m-by-hidolen` | four-stem | Mini-BS-RoFormer V2.5 (46.2M) by HiDolen: bass, drums, other, vocals at 44.1 kHz, 8 s chunks. Needs the `[mini]` extra. **Weights are CC BY-NC 4.0 (non-commercial)** |
| `roformer-model-bs-roformer-fno-instrumental-by-pcunwa` | instrumental | FNO instrumental checkpoint; uses a bundled minimal FNO1d mask-estimator variation |
| `roformer-model-bs-roformer-drumsep-ht-by-sucial` | multi-stem | Drum separator: kick, snare, hihat, tom, cymbal, other (drums-only input); independent hybrid spectral/time-domain implementation, see below |
| `roformer-model-bs-roformer-large-inst-by-pcunwa` | instrumental | Large-Inst instrumental checkpoint; adds four Transformer pairs inside the mask-estimator head |
| `roformer-model-bs-roformer-hyperace-v2-instrumental-by-pcunwa` | instrumental | HyperACE v2 instrumental checkpoint; uses the HyperACE mask-estimator variation |
| `roformer-model-bs-roformer-hyperace-v2-vocals-by-pcunwa` | vocals | HyperACE v2 vocals checkpoint; uses the HyperACE mask-estimator variation |
| `roformer-model-bs-roformer-leap-vocals-by-pcunwa` | vocals | Leap vocals checkpoint by pcunwa |
| `roformer-model-bs-roformer-leap-instrumental-by-pcunwa` | instrumental | Leap instrumental checkpoint by pcunwa |
| `roformer-model-bs-roformer-leap-xe-vocals-by-pcunwa` | vocals | Leap Xe vocals checkpoint; standard BS trunk |
| `roformer-model-bs-roformer-leap-xe-instrumental-by-pcunwa` | instrumental | Leap Xe instrumental checkpoint; standard BS trunk |
| `roformer-model-bs-roformer-siamese-vocals-by-pcunwa` | vocals | Experimental two-stream Siamese RoFormer trunk |
| `roformer-model-bs-roformer-hyperace-v1-instrumental-by-pcunwa` | instrumental | HyperACE v1 segmentation head |
| `roformer-model-bs-roformer-value-residual-instrumental-by-pcunwa` | instrumental | Experimental learned value-residual trunk |
| `pcunwa-bs-roformer-resurrection-instrumental` / `pcunwa-bs-roformer-resurrection-vocals` | instrumental / vocals | Direct pcunwa Resurrection checkpoints |
| `pcunwa-bs-roformer-revive-v1` / `pcunwa-bs-roformer-revive-v2` / `pcunwa-bs-roformer-revive-v3e` | vocals | Direct pcunwa Revive checkpoint variants |
| `roformer-model-bs-roformer-karaoke-by-anvuew` | karaoke | Karaoke vocals checkpoint by anvuew |
| `roformer-model-bs-roformer-karaoke-by-becruily` | karaoke | Karaoke vocals checkpoint by becruily |
| `roformer-model-bs-roformer-dereverb-by-anvuew-sdr-22-5050` | dereverb | anvuew de-reverberation checkpoint |
| `roformer-model-bs-roformer-mag-vocals-by-anvuew` | vocals | anvuew MAG vocals checkpoint |
| `roformer-model-bs-roformer-vocals-ft1-by-anvuew` | vocals | anvuew FT1 vocals checkpoint |
| `roformer-model-bs-roformer-vocals-by-anvuew` | vocals | anvuew vocals checkpoint |
| `roformer-model-bs-roformer-vocals-resurrection-by-unwa` | vocals | Vocals Resurrection by unwa |
| `roformer-model-bs-roformer-vocals-revive-v3e-by-unwa` | vocals | Vocals Revive V3e by unwa |
| `roformer-model-bs-roformer-vocals-revive-v2-by-unwa` | vocals | Vocals Revive V2 by unwa |
| `roformer-model-bs-roformer-vocals-revive-by-unwa` | vocals | Vocals Revive by unwa |
| `roformer-model-bs-roformer-vocals-by-gabox` | vocals | Vocals by Gabox |
| `roformer-model-bs-roformer-instrumental-resurrection-by-unwa` | instrumental | Instrumental Resurrection by unwa |
| `roformer-model-bs-roformer-de-reverb` | dereverb | De-reverberation model |
| ... | ... | See `--list-models` for full list |

**Categories**: multi-stem, mega-stem, four-stem, vocals, karaoke, instrumental, dereverb

The MVSep Mega entry exposes 53 raw stems from one BS-RoFormer checkpoint. It is
useful for broad stem discovery, but it is much larger than the default model and
the upstream release notes warn that individual stems may be weaker than
specialized models.

HyperACE v1/v2, FNO, and Large-Inst checkpoints use model variations: the
RoFormer trunk is the same, but the mask estimator head is different. Siamese
and Value Residual checkpoints use distinct trunk variations. Registry-selected
models load these variations automatically. The FNO variation is a bundled
minimal FNO1d inference implementation, so installing this package does not pull
in the full `neuraloperator` research framework. The Large-Inst variation adds
four alternating time/frequency Transformer pairs before the mask MLP.

The drum separator `roformer-model-bs-roformer-drumsep-ht-by-sucial` is a different
architecture (HT-RoFormer: a spectral branch plus a time-domain U-Net with cross-attention
bridges) and is selected by registry `variation = "ht_roformer"`, or `--model_type ht_roformer`
with explicit paths. Its code in `bs_roformer/ht_roformer.py` is an independent implementation
written to load the author's published weights; no code from the author's repository is
included, and its output matches the author's reference bit for bit in the verified profile.
It follows its author's own whole-track chunking (chunks flush to the end, fades on interior
boundaries only, no border padding) rather than the MSST path used by the other models, because
only that reproduces the author's output exactly. Run it on drums-only audio; the chunk length (266240) must stay a multiple of 1024 and the
model standardises the input itself, so do not add normalisation. The weights carry **no stated
licence** and the author's README says they are **strictly prohibited for commercial use**.

Mini-BS-RoFormer V2.5 (`variation = "mini"`) is a different network from the
lucidrains-style trunk above (grouped-query attention, register tokens, learned time
compression, probe pooling), so it has its own module,
`src/bs_roformer/mini_bs_roformer.py`. Its registry entry pairs the authors' `config.json`
with `model.safetensors` and carries the authors' inference settings (one 8 s training
chunk, 50% overlap). It separates whole tracks with the authors' own chunking instead of
the generic overlap-add, because its stems depend on where chunks fall. The module is an
independent implementation, verified bit for bit against the authors' reference model on
the same weights and audio, and contains none of the authors' code. The package code stays
MIT; the downloaded weights keep their own **CC BY-NC 4.0** licence (mirror:
`koidn/Mini-BS-RoFormer-V2.5-46.2M`, byte-identical). The older HiDolen V2 and original
Mini-BS-RoFormer checkpoints are not supported: they use different architectures and config
formats.

> As of the 2026-07-12 re-audit, all registry entries have a live download
> URL (see the availability note in [What This Project Will NEVER Bundle](#what-this-project-will-never-bundle)).

## Registry Helpers

```python
from bs_roformer import MODEL_REGISTRY

# List all categories
print(MODEL_REGISTRY.categories())

# List models by category
for model in MODEL_REGISTRY.list("vocals"):
    print(model.name, model.checkpoint)

# Search models
results = MODEL_REGISTRY.search("unwa")
for m in results:
    print(m.slug)

# Pretty-print all models
print(MODEL_REGISTRY.as_table())
```

---

## What This Project Will NEVER Bundle

Model weights are **never bundled or committed to this repository**. Every
checkpoint is downloaded at runtime from its registry-recorded source,
sha256-verified against `src/bs_roformer/config/checkpoints.toml`, and cached
locally -- a mismatch deletes the file and retries instead of silently
keeping a corrupt checkpoint.

### Where weights live

Downloads default to `~/.cache/bs-roformer-infer/<model-slug>/`. The location is
configurable, resolved in this order:

1. Explicit argument: `--models_dir` (inference CLI), `--output-dir` (download CLI), or `ensure_model_assets(..., models_dir=...)` (API)
2. The `BS_ROFORMER_MODELS_PATH` environment variable
3. The default `~/.cache/bs-roformer-infer/`

A relative `./models` directory (the pre-0.1.4 default) is still searched as a
read fallback, so existing downloads keep working without re-fetching.

### Auto-download

When `bs-roformer-infer` runs without `--model_path`/`--config_path`, the
requested registry model (default: BS-RoFormer-SW) is looked up in the
directories above and downloaded on first use. Downloads are verified against
the sha256 checksums recorded in `src/bs_roformer/config/checkpoints.toml`; a
mismatch deletes the file and retries instead of keeping a corrupt checkpoint.

### Manual download (offline / air-gapped)

The recommended BS-RoFormer-SW model needs one file (its config ships inside
the package):

| File | URL | sha256 |
|------|-----|--------|
| `BS-Rofo-SW-Fixed.ckpt` (699,412,152 bytes) | <https://huggingface.co/enerjazzer/BS-ROFO-SW-Fixed/resolve/main/BS-Rofo-SW-Fixed.ckpt> | `24e7d35ee9c64415673d3fd33e06a67cac2c103c5df6267ba1576459c775916e` |

Place it at
`~/.cache/bs-roformer-infer/roformer-model-bs-roformer-sw-by-jarredou/BS-Rofo-SW-Fixed.ckpt`
(or the equivalent path under your `BS_ROFORMER_MODELS_PATH`), and inference
will pick it up without network access.

Additional registry assets (see CHANGELOG for full provenance) download from
these mirrors:

| Model | File | URL | sha256 |
|-------|------|-----|--------|
| De-Reverb | `deverb_bs_roformer_8_384dim_10depth.ckpt` (361,499,604 bytes) | <https://huggingface.co/Politrees/UVR_resources/resolve/main/models/Roformer/BandSplit/deverb_bs_roformer_8_384dim_10depth.ckpt> | `9c38653aaa5e49f2f7b84dd3be2b6b679e0cbea23978e6b48389ee6f0a914768` |
| De-Reverb (config) | `deverb_bs_roformer_8_384dim_10depth_config.yaml` (2,358 bytes) | <https://huggingface.co/anvuew/dereverb_bs_roformer/resolve/main/archive/deverb_bs_roformer_8_384dim_10depth.yaml> **(author's file — NOT Politrees' similarly-named copy, which silently uses the wrong `stft_hop_length`; see CHANGELOG)** | `a87cf93b36b9a20d25a9cc4f78a2541ea0033988e7b6c38dcf0029e9290af816` |
| Chorus Male-Female by Sucial | `model_chorus_bs_roformer_ep_267_sdr_24.1275.ckpt` (527,121,477 bytes) | <https://huggingface.co/Politrees/UVR_resources/resolve/main/models/Roformer/BandSplit/model_chorus_bs_roformer_ep_267_sdr_24.1275.ckpt> | `123c00786bdbc6bd462dddb35cd21fd6ae99ab8319f93f63a8abc1012e593d94` |
| Instrumental Resurrection by unwa | `bs_roformer_instrumental_resurrection_unwa.ckpt` (204,483,033 bytes) | <https://huggingface.co/Politrees/UVR_resources/resolve/main/models/Roformer/BandSplit/model_BandSplit-Roformer_Resurrection_Instrumental_by-Unwa.ckpt> | `16311025a5133ae6411760ccfe9e3e66b31a01d9d8bec0a03fa7ec4bedac7a15` |
| Male-Female by aufr33 | `bs_roformer_male_female_by_aufr33_sdr_7.2889.ckpt` (527,119,779 bytes) | <https://huggingface.co/Politrees/UVR_resources/resolve/main/models/Roformer/BandSplit/bs_roformer_male_female_by_aufr33_sdr_7.2889.ckpt> | `3cf11736d1b42a11ae55d8299316585921477dd2a671b24b663660846ca9861b` |
| Vocals by Gabox | `bs_roformer_vocals_gabox.ckpt` (639,254,584 bytes) | <https://huggingface.co/Politrees/UVR_resources/resolve/main/models/Roformer/BandSplit/bs_roformer_voc_gabox.ckpt> | `18d58efe5e949e70fab11b875329af6d06ef11ccc29574bfe943fb57cc827f38` |
| Vocals Resurrection by unwa | `bs_roformer_vocals_resurrection_unwa.ckpt` (204,510,749 bytes) | <https://huggingface.co/Politrees/UVR_resources/resolve/main/models/Roformer/BandSplit/model_BandSplit-Roformer_Resurrection_Vocals_by-Unwa.ckpt> | `9dbfe5cb572e4ed32a15ec727d7bd06c8d7aba97509e6fda5bc008bb1e0b2dd5` |
| Vocals Revive by unwa | `bs_roformer_vocals_revive_unwa.ckpt` (639,326,600 bytes) | <https://huggingface.co/Politrees/UVR_resources/resolve/main/models/Roformer/BandSplit/bs_roformer_revive_by_unwa.ckpt> | `f1d7e4bfdfef07c6b2bc1d65283a7d03c3c38f8c7dbc8d729b785f93c8b8699a` |
| Vocals Revive V2 by unwa | `bs_roformer_vocals_revive_v2_unwa.ckpt` (639,326,600 bytes) | <https://huggingface.co/Politrees/UVR_resources/resolve/main/models/Roformer/BandSplit/bs_roformer_revive_v2_by_unwa.ckpt> | `58098850c882a7472dad39f99fb8040ce6eaafe671cfe9881d89aea276bbb5f5` |
| Vocals Revive V3e by unwa | `bs_roformer_vocals_revive_v3e_unwa.ckpt` (639,326,600 bytes) | <https://huggingface.co/Politrees/UVR_resources/resolve/main/models/Roformer/BandSplit/bs_roformer_revive_v3_by_unwa.ckpt> (hosted there without the trailing "e" — same file) | `1b0751b9a15c591407c3b77f08eb4ad3005e42e96051f3f2b39760f1130c467b` |
| Large-Inst by pcunwa | `bs_large_v2_inst.ckpt` (238,214,371 bytes) | <https://huggingface.co/pcunwa/BS-Roformer-Large-Inst/resolve/main/bs_large_v2_inst.ckpt> | `09251ab8b5bb892414a6ab8aa80a1be30c17852d5e7f4e76943610de049e4bc4` |
| Large-Inst by pcunwa (config) | `bs_large_v2_inst_config.yaml` (1,973 bytes) | <https://huggingface.co/pcunwa/BS-Roformer-Large-Inst/resolve/main/config.yaml> | `85d10906007df21ee48dbb86faa09205609274eb38ea224dce767e2844d0a934` |
| Drumsep HT by Sucial | `drumsep_ht_roformer.ckpt` (746,878,931 bytes) | <https://huggingface.co/Sucial/drumsep-ht-roformer/resolve/717af2bab57222c354545bea8772961a4ade345b/drumsep_ht_roformer.ckpt> | `23e34eaffef9960df0ab7269aa219a80ddbd3acabf68c1cd868337dbe918b96f` |
| Drumsep HT by Sucial (config) | `drumsep_ht_roformer.yaml` (3,255 bytes) | <https://huggingface.co/Sucial/drumsep-ht-roformer/resolve/717af2bab57222c354545bea8772961a4ade345b/drumsep_ht_roformer.yaml> | `36e0989c6c6b2c08ff4ffded033b721decf0afb2ff7abc3226a1c415546f31e5` |
| Mini V2.5 46M by HiDolen | `mini_bs_roformer_v2_5_46m.safetensors` (92,409,096 bytes) | <https://huggingface.co/HiDolen/Mini-BS-RoFormer-V2.5-46.2M/resolve/7c9eaec2623374cdaacc199304fb56cbae3a42d5/model.safetensors> | `0f173c42b871f849905db96c4197488b683e0398af4673b902e60dd347785180` |
| Mini V2.5 46M by HiDolen (config) | `mini_bs_roformer_v2_5_46m_config.json` (2,133 bytes) | <https://huggingface.co/HiDolen/Mini-BS-RoFormer-V2.5-46.2M/resolve/7c9eaec2623374cdaacc199304fb56cbae3a42d5/config.json> | `5f228ea7ec785a3cc8b465b74aadc1cf1f62a94dbf3afe3c3dfde121ddc263ab` |

The Chorus/Male-Female-aufr33 config
(`config_chorus_male_female_bs_roformer.yaml`) and the three Revive
checkpoints' shared config (`config_bs_roformer_vocals_revive_unwa.yaml`) are
also fetched from Politrees/UVR_resources — see `config/checkpoints.toml` for
the exact URLs and hashes.

### Download CLI (manual path)

```bash
# List available models
bs-roformer-download --list-models

# Download the recommended model into the cache dir
bs-roformer-download --model roformer-model-bs-roformer-sw-by-jarredou

# Download into a custom directory
bs-roformer-download --model roformer-model-bs-roformer-sw-by-jarredou --output-dir ./models
```

> **Note on download availability** (re-audited 2026-07-23): all registry
> models now have live download sources. The 9 that fell back to the dead
> upstream TRvlvr repository were re-hosted to Politrees/UVR_resources (with
> the De-Reverb config sourced from the author's anvuew/dereverb_bs_roformer
> repo instead — see CHANGELOG for why). Run
> `python tools/check_weights_liveness.py` (needs network) to re-check.

---

## Development

Maintainer working records resolve through the machine-local Shape workspace
registry. Resolve this checkout and read its connected project before continuing
planned work; package behavior and verification remain documented here and in
[CLAUDE.md](CLAUDE.md).

```bash
# Clone repository
git clone https://github.com/openmirlab/bs-roformer-infer.git
cd bs-roformer-infer

# Install with UV
uv sync --extra dev

# Install with pip
pip install -e ".[dev]"
```

```bash
uv run pytest -q       # unit tests (network- and realweights-marked tests deselected by
                        # default -- the latter need real hardware and real checkpoints)
uv run ruff check .    # lint
```

---

## License

MIT License - see [LICENSE](LICENSE) for details.

Model weights keep the licences their authors chose; the MIT licence covers this package's
code only. The Mini-BS-RoFormer V2.5 weights are CC BY-NC 4.0 (non-commercial use only).

This project includes code and configurations adapted from:
- **BS-RoFormer** (MIT) - Phil Wang
- **python-audio-separator** (MIT) - Andrew Beveridge

---

## Support

For issues and questions:
- **GitHub Issues**: [github.com/openmirlab/bs-roformer-infer/issues](https://github.com/openmirlab/bs-roformer-infer/issues)
