"""Real weights: peak GPU memory of demix_track must not grow with input length."""
import pytest
import torch

from bs_roformer import utils
from bs_roformer.clean_api import BSRoformerSession


@pytest.mark.realweights
def test_peak_gpu_memory_independent_of_length():
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    try:
        session = BSRoformerSession(device="cuda").load()
    except FileNotFoundError as exc:
        pytest.skip(f"default checkpoint not cached: {exc}")
    model, config = session._model, session._config
    peaks = []
    gen = torch.Generator().manual_seed(0)
    for seconds in (40, 160):
        mix = (torch.rand(2, seconds * 44100, generator=gen) - 0.5) * 0.2
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        utils.demix_track(config, model, mix, torch.device("cuda"))
        peaks.append(torch.cuda.max_memory_allocated())
    session.close()
    # A whole-track GPU accumulator would add ~0.35 GB per extra minute for six stems.
    assert peaks[1] - peaks[0] < 50e6, [p / 1e9 for p in peaks]
    if torch.cuda.get_device_name(0) == "NVIDIA GeForce RTX 4090" and torch.__version__ == "2.9.1+cu128":
        # Verified row groups bring the SW peak from 2.15 GB to 1.28 GB on the recorded stack.
        assert peaks[0] < 1.5e9, peaks[0] / 1e9
