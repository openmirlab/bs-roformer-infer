# bs-roformer-infer -- CLAUDE.md

## Scope

The default BS-RoFormer-SW checkpoint has **unknown** weight licensing and an
unverified trainer. Its stable slug retains `by-jarredou` as a historical
release label, not verified authorship. The checkpoint TOML and README record
the current mirror and ONNX exporter evidence; do not infer weight permissions
from this package's MIT code license or another rehost's label.

bs-roformer-infer is an inference-only package wrapping BS-RoFormer
(Band-Split RoPE Transformer) music source separation. It reprovides the
[lucidrains/BS-RoFormer](https://github.com/lucidrains/BS-RoFormer)
architecture as a pip-installable, PyTorch-based CLI + Python API with
automatic checkpoint management: no training code, no UVR GUI dependency.
Package metadata credits the upstream implementation and configuration
authors, the paper authors, and this package's contributor in `authors`;
OpenMIRLab is listed as `maintainers`.

Devices preserve legacy `None` auto-selection and also accept explicit `auto`,
`cpu`, `cuda`, and `cuda:N`; an explicitly requested accelerator that is
unavailable must raise, never downgrade silently. `auto` means CUDA-else-CPU.
`device="mps"` raises a clear `ValueError` -- MLX/Apple Silicon (MPS) support
was removed org-wide (2026-09-14); this package has no
non-CUDA accelerator path. Sessions may
release and reload models, but closed sessions are terminal. `cache_info()` and
loading share the download resolver, which reads package-owned checkpoints TOML.
Given an input folder of WAV files, it produces separated stems (vocals,
drums, bass, guitar, piano, other) plus an `*_instrumental.wav` per track.
See README.md for the public API, CLI, and full model registry.

**In scope**: inference (forward pass) only; a 35-entry registry
(`src/bs_roformer/config/checkpoints.toml`) spanning multi-stem, 53-stem mega,
four-stem, vocals, karaoke, instrumental, and de-reverb checkpoints; sha256-verified auto-download with a
configurable-dir UX contract (explicit arg > `$BS_ROFORMER_MODELS_PATH` >
`~/.cache/bs-roformer-infer`, legacy `./models` honored as a read fallback);
manual/offline install path; a download CLI (`bs-roformer-download`)
independent of the inference CLI.

**Out of scope, forever**: training/fine-tuning code, the UVR GUI itself,
hosting or mirroring checkpoint bytes in this repo's git history (weights are
always fetched at runtime -- see README's "What This Project Will NEVER
Bundle").

## Module layout

- `src/bs_roformer/bs_roformer.py`, `attend.py` -- the BS-RoFormer model
  architecture (from lucidrains/BS-RoFormer), with upstream-compatible
  `mlp_expansion_factor` pass-through for MaskEstimator checkpoint parity and
  explicit `mask_estimator_variant` selection for supported architecture heads.
- `src/bs_roformer/hyperace.py` -- the HyperACE mask-estimator variation used by
  pcunwa HyperACE v2 checkpoints. The RoFormer trunk remains in `bs_roformer.py`;
  this module owns only the segmentation head and its helper blocks.
- `src/bs_roformer/hyperace_v1.py` -- the separate HyperACE v1 segmentation head;
  v1 and v2 remain separate because their decoder state trees differ.
- `src/bs_roformer/siamese.py` -- the clean-room two-stream transformer trunk used
  by the pcunwa Siamese checkpoint.
- `src/bs_roformer/fno.py` -- the FNO mask-estimator variation used by
  pcunwa's instrumental FNO checkpoint. It reimplements the minimal FNO1d
  inference surface needed by the checkpoint instead of depending on the full
  `neuraloperator` research framework.
- `src/bs_roformer/large_inst.py` -- the Large-Inst mask-estimator variation
  used by pcunwa's `bs_large_v2_inst.ckpt`. The RoFormer trunk remains in
  `bs_roformer.py`; this module owns the four extra time/frequency Transformer
  pairs inserted before the mask MLP.
- `src/bs_roformer/ht_roformer.py` -- `HTRoformer`, the independent hybrid
  spectral/time-domain drum model for Sucial's `drumsep-ht-roformer` weights
  (registry `variation = "ht_roformer"`, or `model_type = "ht_roformer"`). Own code
  written from the architecture: the author's repo has no licence, so never paste
  from it; key names match the checkpoint only so it loads strictly. It reuses
  `Attention`, `FeedForward`, `BandSplit`, `MaskEstimator`, `RMSNorm`; its own
  `AxialStack`, `DefaultDispatchAttend` and `FullPrecisionRotary` exist because the
  stock blocks round differently (operand order, pinned SDPA kernel, fp16 rotary
  phases) and bit-parity with the reference was the goal. Chunks must be a
  multiple of 1024; the model standardises input itself (no `normalize`).
  `HTRoformer.separate_track` reproduces the author's whole-track chunking (step =
  chunk // overlap, last chunk flush to the end, fades on interior boundaries only,
  no reflect border padding); `demix_track` delegates to any model defining
  `separate_track`, so only this family leaves the MSST path (kept byte for byte for
  all others). The MSST path differs from the author's pipeline at edges and joins.

- `src/bs_roformer/mini_bs_roformer.py` -- independent implementation of HiDolen's
  Mini-BS-RoFormer V2.5 (registry `variation = "mini"`): GQA attention, register tokens,
  learned time compression and probe-pooled stem embeddings, reading the authors'
  `config.json` + `.safetensors`. It reuses no `bs_roformer.py` block, contains none of
  the authors' (CC BY-NC 4.0) code, and its parameter names equal the safetensors keys so
  loading is strict. `safetensors` is the optional `[mini]` extra; `load_safetensors`
  raises an install hint without it. Chunk/overlap/stems come from the registry entry's
  `inference` table because config.json records only the training chunk.
- `backbone_variant = "value_residual"` enables the experimental learned
  value-residual trunk; standard models keep their original state layout.
- `src/bs_roformer/model_registry.py` -- `BSModel` + `MODEL_REGISTRY`,
  backed by `config/checkpoints.toml` so new models don't need a code change.
  `MODEL_REGISTRY.get()` accepts slug, friendly name, or checkpoint filename.
- `src/bs_roformer/download.py` -- checkpoint/config download, sha256
  verification, models-dir resolution, and the `bs-roformer-download` CLI.
  `ensure_model_assets()` is the auto-download entry point `inference.py`
  calls on first use. Resolution precedence per asset: `config/checkpoints.toml`
  URL > packaged local file under `configs/` (configs only) >
  `DEFAULT_CKPT_BASE_URL`/`DEFAULT_CONFIG_BASE_URL` construction (legacy
  fallback path only; the old TRvlvr repo is dead -- see "Weights hosting"
  below).
- `src/bs_roformer/inference.py` -- the `bs-roformer-infer` CLI: folder-batch
  separation, chunked overlap-add, weights auto-resolve via `download.py`.
  `run_folder()` owns folder iteration, stem naming, instrumental derivation,
  the manifest, and the chunked Torch inference itself (via `utils.demix_track`)
  in one place. This used to sit behind a `backends/` package (a
  `SeparationBackend` seam + `TorchBackend` + `ChunkingPlan`) that dispatched
  between Torch and an MLX backend by name; both the MLX backend and that
  now-single-implementation seam were removed org-wide on 2026-09-14.
  The experimental framework/device surface was removed before release, so no
  compatibility shim was needed; independent checkpoint/downloader and config
  fixes were retained. `run_folder()` is torch-only again, matching its
  pre-seam shape (see Git history around `870c64c`) plus the manifest/
  `output_format` features added since.
- `src/bs_roformer/clean_api.py` -- `BSRoformerSession`, the public Python
  facade README leans on: explicit session lifecycle, lazy loading, and a thin
  inference call that delegates to `inference.run_folder()` (its own resident
  model, directly -- no backend indirection) and surfaces the exact output
  files it wrote rather than inventing metadata from the registry.
- `src/bs_roformer/utils.py` -- `demix_track` (chunk/step/fade/border numbers
  computed inline; not shared via a `ChunkingPlan`, since there is only one
  caller), `get_model_from_config` (converts YAML `!!python/tuple` lists back
  to real tuples post-safe-load).
- `src/bs_roformer/config/checkpoints.toml` -- the live registry source and
  patch point for dead URLs, with recorded sha256 + size per downloadable
  asset. Edit this file first before touching `download.py`.
- `src/bs_roformer/data/*.json` -- legacy compatibility/audit views kept in
  the repository but intentionally excluded from the wheel; runtime reads
  `config/checkpoints.toml`.
- `tools/check_weights_liveness.py` -- HEADs every registry URL; needs
  network, not run in default CI (see Testing below).

## Weights hosting (org constitution article 4)

All 49 registry models download from third-party hosts at runtime; none are
committed to this repo. Provenance has moved twice already, both discovered
by outage rather than announcement:

1. The original `jarredou` Hugging Face account behind the default
   BS-RoFormer-SW checkpoint was deleted (discovered 2026-06); repointed to
   `enerjazzer/BS-ROFO-SW-Fixed`.
2. The other 9 registry models fell back to the (now-dead) upstream
   `TRvlvr/model_repo` GitHub Releases URL. Re-audited and re-hosted
   2026-07-12 to `Politrees/UVR_resources` on Hugging Face, cross-verified
   sha256-identical against at least one other independent host per model
   before being written to the package registry -- full per-model provenance is
   in CHANGELOG.md's `[0.1.5]` entry. One exception: the De-Reverb model's
   *config* (not checkpoint) uses the author's
   `anvuew/dereverb_bs_roformer` copy rather than Politrees' similarly-named
   one, because the two diverge on `stft_hop_length` (512 vs 441) and the
   Politrees value silently degrades output rather than erroring -- do not
   "fix" this back to the Politrees config file.
3. The MVSep Mega 53-stem checkpoint comes from
   `ZFTurbo/Music-Source-Separation-Training` release `v1.0.21`; it strict-loads
   only when `mlp_expansion_factor: 2` reaches `MaskEstimator`. It is
   memory-heavy; upstream recommends at least 16GB VRAM and notes individual
   stems may be weaker than specialized models.
4. The 2026-07-23 BS-RoFormer scout added registry-only checkpoints that
   strict-loaded and passed a short forward probe: ZFTurbo MUSDB18HQ, anvuew
   vocals/MAG/karaoke/de-reverb, pcunwa Leap vocals/instrumental, and becruily
   karaoke. HyperACE v2 was then added as a supported MaskEstimator variation:
   registry metadata marks the two pcunwa HyperACE v2 checkpoints with
   `variation = "hyperace"`, which the CLI and clean API inject into model
   construction. The pcunwa FNO instrumental checkpoint was then added with
  `variation = "fno"` after strict-loading against the bundled minimal FNO1d
  implementation and passing a short forward probe.
5. pcunwa's Large-Inst instrumental checkpoint uses the normal trunk but adds
   four alternating time/frequency Transformer pairs inside the MaskEstimator.
   Registry metadata marks it with `variation = "large_inst"`; strict-loading
   `bs_large_v2_inst.ckpt` reports zero missing and zero unexpected keys, and a
   short forward probe returns finite output.
6. The pcunwa inventory covers 16 BS checkpoints: Leap standard/Xe, Siamese,
   HyperACE v1/v2, FNO, Large-Inst, Resurrection, Revive, and Value Residual.
   The three new architecture-specific checkpoints strict-loaded on 2026-07-31.
   Siamese and Value Residual use trunk implementations rather than mask heads.

7. Sucial's drum separator (HT-RoFormer) is a separate architecture, implemented
   independently in `ht_roformer.py` and selected with `variation = "ht_roformer"`.
   License is `none-stated` (README says no commercial use); URLs are pinned to
   Hugging Face commit `717af2b`. Category `multi-stem` is the closest existing one;
   its six stems are kick, snare, hihat, tom, cymbal, other (order from the config).

`config/checkpoints.toml` is the single patch point for a future re-host; it
does not require a code change. See README's "What This Project Will NEVER
Bundle" for the user-facing contract (auto-download, manual path, sha256
verification, cache location).

## Testing

Run with `uv run pytest -q` (installs via `uv sync --extra dev`; see
Development below). Test files:

- `tests/test_model_configs.py` -- every bundled/downloaded config loads via
  `yaml.safe_load()`, the `!!python/tuple`-to-tuple conversion runs, and
  models instantiate without beartype errors. Also runnable standalone
  (`python tests/test_model_configs.py`) for a human-readable summary.
- `tests/test_download.py` -- packaged-config matching and override-URL
  resolution regressions (covers two real release-blocking bugs: a filename
  mismatch that silently forced network fetches, and the jarredou outage --
  a future silent revert of the registry to a dead URL should fail this
  test, not ship quietly).
- `tests/test_weights_ux.py` -- sha256 verification wiring (a wrong hash
  must delete the file, not ship it) and models-dir resolution precedence,
  offline (temp files + monkeypatched `requests`).
- `tests/test_lifecycle_contract.py` -- device contract (including
  `test_mps_always_raises`: `device="mps"` must raise `ValueError`
  regardless of hardware -- MLX/MPS support was removed org-wide,
  2026-09-14) and session lifecycle/cache-resolver behaviour.
- `tests/test_weights_liveness.py` -- HEADs every registry URL for real.
  Marked `network` and **deselected by default**
  (`addopts = "-m 'not network'"` in pyproject.toml); CI never needs network
  access. Run explicitly before a release: `pytest -m network
  tests/test_weights_liveness.py -v`, or `python
  tools/check_weights_liveness.py` directly.
- `tests/test_mini_bs_roformer.py` -- tiny-model forward/shape, strict safetensors round
  trip, missing-dependency hint, selection and registry metadata, end-to-end `demix_track`.
- `tests/test_mini_golden.py` -- Mini V2.5 real-weights golden digest (`realweights`).
- `tests/test_pcunwa_coverage.py` -- locks the 16-checkpoint pcunwa inventory
  and its architecture variation metadata.
- `tests/test_ht_roformer.py` -- tiny random-weight HTRoformer checks (shapes,
  strict state_dict round-trip, shared biases, config selection, demix path).
- `tests/test_ht_roformer_golden.py` -- `realweights`: sha256 digests of the real
  checkpoint's output on a 16384-sample deterministic input (fp32 and CUDA
  autocast), recorded after proving bit-equality with the author's reference
  (needs the checkpoint in `~/.cache/bs-roformer-infer/<slug>/`, CUDA, and the
  recorded RTX 4090 / torch 2.9.1+cu128 profile; otherwise skips). Run:
  `pytest -m realweights tests/test_ht_roformer_golden.py`.
- Reference parity (2026-12-18, RTX 4090, torch 2.9.1+cu128, one 266240-sample
  chunk of real stereo audio): `torch.equal` is True against the author's
  `HybridTransformerRoFormer` for CPU fp32, CUDA fp32 and CUDA autocast, max abs
  difference 0.0, with weights frozen as `prepare_model_for_inference` does. Against
  the reference left un-frozen on CPU the max abs difference is 4.5e-7 -- that is the
  reference differing from itself (requires_grad changes matmul folding), not our code.
  Whole 30 s clip through `BSRoformerSession` vs the author's pipeline (their helpers,
  float output): bit-identical on CPU fp32 and CUDA autocast. Pitfall found on the way:
  `run_folder` passes an interleaved (transposed) tensor and the model's rounding
  depends on layout, hence `mix.contiguous()` in `separate_track`.
- `tools/probe_pcunwa_models.py` -- downloads, strict-loads, and optionally runs
  a short forward pass for the pcunwa inventory.

CI (`.github/workflows/test.yml`) matrixes Python 3.10-3.13, all
`not network`-marked; run `uv run pytest -q` to get current pass/deselect
counts rather than trusting numbers recorded here.

## File-top header convention

Every load-bearing module under `src/bs_roformer/` starts with a header of
this shape (as the module docstring): one-line title, then 2-3 sentences on
what the file is for and why it's shaped this way (including known failure
modes and the fix, where relevant), then a `Reads:` line naming what it
imports from inside the package. This convention is already in place across
the package (see `download.py`, `inference.py`, `model_registry.py`); keep
headers in sync as files change.

## Development

```bash
uv sync --extra dev      # install package + dev deps (pytest, ruff)
uv run pytest -q         # unit tests (network- and realweights-marked tests deselected --
                          # the latter need real hardware and real checkpoints)
uv run ruff check .      # lint
```

`pip install -e ".[dev]"` is the pip-only equivalent (used by
`.github/workflows/publish.yml`'s release-gate test run).
## OpenMIRLab inference contract

This package is inference-only. Its clean facade provides an explicit lifecycle session (load, ready-only infer, release, close, status, cache_info, and context-manager support) while retaining legacy one-shot entry points for compatibility. Package-owned checkpoint configuration records URLs and integrity metadata; generic checkpoint overrides do not require code changes.

## Distribution policy (2026-10-05)

Install the current source from `https://github.com/openmirlab/bs-roformer-infer`. GitHub release workflows verify and build distributions but do not upload to PyPI. Existing PyPI versions, where any exist, are historical snapshots. Update installation examples to use Git when changing this package.

## Mini-BS-RoFormer V2.5 (2026-12-18)

- Parity: with identical weights and one 8 s chunk of real stereo audio, `MiniBSRoformer`
  vs the authors' reference (transformers 5.27.1 `trust_remote_code`, torch 2.9.1, RTX 4090)
  is bit-identical (`torch.equal`, max abs diff 0.0) on CPU fp32, CUDA fp32 and CUDA bf16.
  Re-verify after touching the module: run the reference (CC BY-NC code, never copy it into
  the repo) in a throwaway venv and compare `model(chunk)` with `torch.equal`.
- Package precision path (fp32 weights, fp16 autocast, fp16 Linear storage) is finite and
  within 45.7 dB SNR of the fp32 output; the authors' own bf16 run is only 18.4 dB from fp32.
- Chunking: the stems depend on chunk alignment (probe pooling over the whole chunk), so
  `MiniBSRoformer.separate_whole_track` follows the authors' whole-clip scheme (chunk = configured
  chunk, hop = chunk // 2, `gap_size` zero edges plus linear fades of chunk // 10, tail
  zero-padded to whole hops, weight-normalised sum). `demix_track` delegates to any model
  that defines `separate_whole_track` (the full demix_track protocol); HTRoformer uses `separate_track`; every other model keeps the unchanged path.
  Whole-clip vs the authors' `separate()` on a 30 s clip: CPU fp32 bit-identical when
  parameters are not frozen and their batch_size is 1. Their batch_size=2 differs by ~5e-7
  (a different kernel shape per batch; the model itself is bit-identical at batch 2).
  `prepare_model_for_inference` freezes parameters, which selects different CPU kernels:
  session output then differs by at most 2.4e-7. CUDA bf16 (non-autocast) is bit-identical
  to theirs at batch 1; the package's fp16 autocast path is 65-70 dB from their CUDA fp32.
- Realweights golden: `tests/test_mini_golden.py` (`pytest -m realweights`, needs the
  checkpoint in `$BS_ROFORMER_MODELS_PATH` and `safetensors`).
- Not supported: HiDolen V2-46.8M and Mini-BS-RoFormer (different architectures/config).

## Memory changes (2026-12-18, issue 11)

- `demix_track` keeps whole-track tensors on the CPU. The weighted product is still
  computed on the device, and fp32 addition and division are IEEE-exact on either
  device, so outputs are unchanged. Verified with `pytest -m realweights` (bit-exact)
  and a whole-song comparison of all six SW stems against the previous main, on
  5- and 30-minute inputs (identical SHA-256 digests).
- `prepare_model_for_inference` freezes parameters and, on CUDA, stores `nn.Linear`
  weights in fp16. Families with fp32-only regions are excluded by module name
  (`_FP16_STORAGE_EXCLUDED_MODULES`); `tests/test_prepare_model.py` covers both paths.
- Known pre-existing failure, unrelated to this change: `leap-xe-vocals-by-pcunwa`
  (chunk_size 881559) raises a size mismatch in `demix_track` on main as well.

## Row groups (2026-12-18, issue 11)

- Transformer rows are independent, so `_row_grouped` runs them in groups when the
  input shape `(rows, sequence, dim)` is in `VERIFIED_ROW_GROUPS`. Bit-identity depends
  on the kernels chosen per group shape: for SW only 3 groups (time) and 1/3/4/5/9/10/11
  (frequency) were exact; chunk 485100 MelBand-style shapes had no exact count. Add a
  shape only after `tests/test_row_groups.py`-style equality on the recorded stack.
- Verified: realweights golden bit-exact; SW identical at 9 edge lengths and a 5-minute
  song; leap-xe identical on a 5-minute song; interleaved idle-GPU A/B (3 rounds) faster
  every round. `test_memory_length` fails without row groups (2.15 GB > 1.5 GB).

