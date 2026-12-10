import copy

import pytest
import torch
from torch import nn

from shortcuts.data import GaussianMixture, load_digits
from shortcuts.evaluator import fit_evaluator
from shortcuts.metrics import mode_metrics, nearest_neighbor_rms, rbf_mmd, sliced_wasserstein
from shortcuts.runtime import load_checkpoint


def test_mmd_distinguishes_equal_shifted_and_collapsed_distributions():
    zeros = torch.zeros(32, 2)
    assert rbf_mmd(zeros, zeros.clone(), 1.0) == pytest.approx(0.0)
    assert rbf_mmd(zeros, zeros + 3, 1.0) > 1.0
    generator = torch.Generator().manual_seed(3)
    reference = torch.randn(256, 2, generator=generator)
    independent = torch.randn(256, 2, generator=generator)
    assert rbf_mmd(zeros, reference, 1.0) > rbf_mmd(independent, reference, 1.0) + 0.05


def test_blocked_mmd_does_not_depend_on_block_size():
    generator = torch.Generator().manual_seed(1)
    x, y = torch.randn(37, 3, generator=generator), torch.randn(29, 3, generator=generator)
    assert rbf_mmd(x, y, 1.5, block_size=7) == pytest.approx(
        rbf_mmd(x, y, 1.5, block_size=256), abs=1e-6
    )


def test_sliced_wasserstein_detects_translation_and_accepts_unequal_counts():
    generator = torch.Generator().manual_seed(4)
    x = torch.randn(100, 2, generator=generator)
    assert sliced_wasserstein(x, x, seed=1) == pytest.approx(0)
    assert sliced_wasserstein(x + 3, x, seed=1) > 2
    assert sliced_wasserstein(x[:70], x, seed=1) < 0.2


def test_mode_metrics_check_both_density_and_unequal_weights():
    mixture = GaussianMixture()
    counts = torch.tensor([25, 20, 15, 10, 10, 8, 7, 5])
    correct = torch.repeat_interleave(mixture.means, counts, dim=0)
    result = mode_metrics(correct, mixture)
    assert result["mode_mass_tv"] < 1e-6
    assert result["in_mode_fraction"] == 1
    assert result["mode_coverage"] == 8
    wrong = mode_metrics(correct * 4, mixture)
    assert wrong["in_mode_fraction"] == 0


def test_nearest_neighbors_return_unclipped_per_dimension_rms():
    x = torch.tensor([[0.0, 0.0], [3.0, 4.0]])
    y = torch.tensor([[1.0, 0.0], [3.0, 3.0]])
    distances, indices = nearest_neighbor_rms(x, y, block_size=1)
    torch.testing.assert_close(distances, torch.full((2,), 0.5 ** 0.5))
    assert indices.tolist() == [0, 1]


def test_near_identical_images_are_not_reported_as_exact_copies_due_to_cdist_roundoff():
    reference = load_digits().train[:30]
    generated = reference.clone() + 1e-5
    distances, _ = nearest_neighbor_rms(generated, reference)
    assert (distances > 5e-6).all()
    exact, _ = nearest_neighbor_rms(reference, reference)
    assert torch.count_nonzero(exact) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA precision/device integration")
def test_nearest_neighbor_cuda_path_matches_cpu_and_uses_gpu_memory():
    reference = load_digits().train[:30]
    generated = reference + 1e-5
    cpu_distance, cpu_indices = nearest_neighbor_rms(generated, reference)
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    distance, indices = nearest_neighbor_rms(generated, reference, device="cuda")
    assert torch.cuda.max_memory_allocated() > baseline
    torch.testing.assert_close(distance, cpu_distance, atol=1e-9, rtol=1e-5)
    torch.testing.assert_close(indices, cpu_indices)
    assert distance.device.type == "cpu" and (distance > 5e-6).all()


def test_frozen_evaluator_never_uses_test_labels_for_training_or_selection(tmp_path):
    torch.set_num_threads(1)
    splits = load_digits()
    fit_evaluator(splits, tmp_path / "original.pt", steps=200)
    changed = copy.deepcopy(splits)
    changed.test_labels = (changed.test_labels + 1) % 10
    fit_evaluator(changed, tmp_path / "changed.pt", steps=200)
    original, changed = load_checkpoint(tmp_path / "original.pt"), load_checkpoint(tmp_path / "changed.pt")
    assert original["validation_accuracy"] > 0.85
    for key in original["model"]:
        torch.testing.assert_close(original["model"][key], changed["model"][key], atol=0, rtol=0)
    assert original["train_indices"] == splits.metadata["indices"]["train"]
    assert original["validation_indices"] == splits.metadata["indices"]["validation"]


def test_consistency_alone_can_accept_a_wrong_constant_field():
    from shortcuts.evaluate import toy_reliability

    class WrongField(nn.Module):
        def forward(self, state, r, t):
            return torch.zeros_like(state)

    metrics, _ = toy_reliability(WrongField(), GaussianMixture(), count=12)
    assert metrics["mean_defect"] == 0
    assert metrics["mean_reference_map_error"] > 0.01
    assert metrics["defect_error_spearman"] is None
