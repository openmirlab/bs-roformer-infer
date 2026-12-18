"""Explicit lifecycle facade for BS-Roformer inference and output manifests.

This module keeps the public Python API small: session lifecycle, lazy loading,
and a thin inference call that delegates to inference.run_folder(). The session
surfaces the exact output files run_folder() wrote, instead of inventing metadata
from the registry, so callers can treat it like a receipt for the work just done.

Reads: .checkpoints (checkpoint_metadata), .download (ensure_model_assets,
get_file_hash), .inference (OutputManifest, SafeLoaderWithTuple, load_run_config,
_sniffed_variation, _select_device, run_folder), .mini_bs_roformer (MINI_VARIATION),
.utils (get_model_from_config, load_checkpoint_state), yaml, ml_collections, torch
"""

from __future__ import annotations

from pathlib import Path

import yaml
from ml_collections import ConfigDict

from .checkpoints import checkpoint_metadata


class BSRoformerSession:
    def __init__(
        self,
        *,
        model_name="roformer-model-bs-roformer-sw-by-jarredou",
        model=None,
        model_path=None,
        config_path=None,
        config=None,
        models_dir=None,
        device=None,
        progress=True,
        checkpoint_url=None,
        checkpoint_sha256=None,
    ):
        self.model_name = model_name
        self._model = model
        self.model_path = Path(model_path) if model_path else None
        self.config_path = Path(config_path) if config_path else None
        self.models_dir = models_dir
        self.device = device
        self.progress = progress
        self.checkpoint_url = checkpoint_url
        self.checkpoint_sha256 = checkpoint_sha256
        self._config = config
        self._status = "ready" if model is not None else "new"

    @property
    def status(self):
        return self._status

    def _metadata(self):
        try:
            return checkpoint_metadata(self.model_name)
        except KeyError:
            return {"artifacts": []}

    def _variation(self):
        from .inference import _sniffed_variation

        return self._metadata().get("variation") or _sniffed_variation(self.config_path)

    def load(self):
        if self._status == "ready":
            return self
        if self._status == "closed":
            raise RuntimeError("cannot load a closed BSRoformerSession")
        self._status = "loading"
        try:
            from .download import ensure_model_assets
            from .inference import SafeLoaderWithTuple, load_run_config
            from .mini_bs_roformer import MINI_VARIATION

            if self.model_path is None or self.config_path is None:
                self.model_path, self.config_path = ensure_model_assets(
                    self.model_name,
                    models_dir=self.models_dir,
                )
            variation = self._variation()
            if variation == MINI_VARIATION:
                self._config = load_run_config(self.config_path, variation, self.model_name)
            else:
                with self.config_path.open() as handle:
                    self._config = ConfigDict(yaml.load(handle, Loader=SafeLoaderWithTuple))

            self._load_torch()
            self._status = "ready"
            return self
        except Exception:
            self._status = "failed"
            raise

    def _verify_checkpoint_hash(self):
        """Refuse a checkpoint whose bytes do not match the recorded digest."""
        from .download import get_file_hash

        expected = self.checkpoint_sha256 or next(
            (
                artifact["sha256"]
                for artifact in self._metadata().get("artifacts", [])
                if artifact.get("kind") == "checkpoint"
            ),
            None,
        )
        if expected and get_file_hash(self.model_path).lower() != expected.lower():
            raise ValueError(f"checkpoint SHA-256 mismatch for {self.model_path}")

    def _load_torch(self):
        """The shipped Torch construction path, preserved step for step."""
        from argparse import Namespace

        from .inference import _select_device
        from .utils import get_model_from_config, load_checkpoint_state, prepare_model_for_inference

        self._model = get_model_from_config(
            "bs_roformer",
            self._config,
            model_variation=self._variation(),
        )
        self._verify_checkpoint_hash()
        self._model.load_state_dict(load_checkpoint_state(self.model_path, map_location="cpu"))
        target = _select_device(Namespace(device=self.device))
        self._model = prepare_model_for_inference(self._model.to(target), target)
        self.device = target

    def infer(self, input_folder, *, store_dir="outputs", verbose=False, output_format="wav_float32"):
        if self._status != "ready" or self._model is None:
            raise RuntimeError("BSRoformerSession must be ready; call load() before infer()")
        from argparse import Namespace

        from .inference import run_folder

        return run_folder(
            self._model,
            Namespace(input_folder=Path(input_folder), store_dir=Path(store_dir)),
            self._config,
            self.device,
            verbose=verbose,
            output_format=output_format,
        )

    def release(self):
        if self._model is not None and hasattr(self._model, "cpu"):
            self._model.cpu()
        self._model = None
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
        if self._status != "closed":
            self._status = "released"

    def close(self):
        self.release()
        self._status = "closed"

    def cache_info(self):
        resolved_checkpoint = self.model_path
        if resolved_checkpoint is None:
            from .download import ensure_model_assets
            try:
                resolved_checkpoint, _ = ensure_model_assets(
                    self.model_name, models_dir=self.models_dir, download_missing=False
                )
            except FileNotFoundError:
                pass
        return {
            "model": self.model_name,
            "status": self._status,
            "device": str(self.device) if self.device is not None else None,
            "model_loaded": self._model is not None,
            "models_dir": str(self.models_dir) if self.models_dir else None,
            "checkpoint_path": str(resolved_checkpoint) if resolved_checkpoint else None,
            "checkpoint_url": self.checkpoint_url
            or next(
                (
                    artifact["url"]
                    for artifact in self._metadata().get("artifacts", [])
                    if artifact.get("kind") == "checkpoint"
                ),
                None,
            ),
        }

    def __enter__(self):
        return self.load()

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


class BSRoformerSeparator:
    def __init__(self, **kwargs):
        self._kwargs = kwargs
        self._session = None

    @property
    def session(self):
        if self._session is None:
            self._session = BSRoformerSession(**self._kwargs).load()
        return self._session

    def __call__(self, input_folder, *, store_dir="outputs", verbose=False, output_format="wav_float32"):
        return self.session.infer(
            input_folder, store_dir=store_dir, verbose=verbose, output_format=output_format
        )


def separate_folder(input_folder, **kwargs):
    allowed = {
        "model_name",
        "model_path",
        "config_path",
        "models_dir",
        "device",
        "progress",
        "checkpoint_url",
        "checkpoint_sha256",
    }
    session_kwargs = {key: value for key, value in kwargs.items() if key in allowed}
    return BSRoformerSeparator(**session_kwargs).session.infer(
        input_folder,
        store_dir=kwargs.get("store_dir", "outputs"),
        output_format=kwargs.get("output_format", "wav_float32"),
    )
