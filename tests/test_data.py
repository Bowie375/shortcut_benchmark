import hashlib
import io
import pickle
import tarfile

import numpy as np
import pytest
import torch

from shortcuts.data import GaussianMixture, load_cifar10, load_digits


def test_analytic_mixture_velocity_has_correct_noise_and_data_limits():
    mixture = GaussianMixture()
    state = torch.tensor([[0.3, -0.7], [-1.2, 2.0]])
    mean = (mixture.means * mixture.weights[:, None]).sum(0)
    torch.testing.assert_close(mixture.velocity(state, torch.ones(2)), state - mean)
    torch.testing.assert_close(mixture.velocity(state, torch.zeros(2)), -state)


def test_analytic_velocity_satisfies_continuity_equation():
    # A sign/covariance mistake in the field violates conservation of probability.
    mixture = GaussianMixture()
    state = torch.tensor([[0.3, -0.7], [1.1, 0.8]], dtype=torch.float64, requires_grad=True)
    time = torch.tensor([0.2, 0.7], dtype=torch.float64, requires_grad=True)
    log_prob = mixture.log_prob(state, time)
    score, time_derivative = torch.autograd.grad(log_prob.sum(), (state, time), create_graph=True)
    velocity = mixture.velocity(state, time)
    divergence = sum(
        torch.autograd.grad(velocity[:, axis].sum(), state, retain_graph=True)[0][:, axis]
        for axis in range(2)
    )
    residual = time_derivative + (score * velocity).sum(1) + divergence
    torch.testing.assert_close(residual, torch.zeros_like(residual), atol=1e-8, rtol=0)


def test_reference_map_preserves_zero_gap_and_is_numerically_convergent():
    mixture = GaussianMixture()
    state = torch.tensor([[0.3, -0.7], [1.1, 0.8]])
    same = mixture.reference_map(state, torch.full((2,), 0.6), torch.full((2,), 0.6), 8)
    torch.testing.assert_close(same, state)
    coarse = mixture.reference_map(state, torch.zeros(2), torch.ones(2), 32)
    fine = mixture.reference_map(state, torch.zeros(2), torch.ones(2), 64)
    torch.testing.assert_close(coarse, fine, atol=5e-4, rtol=5e-4)


def test_seeded_mixture_sampling_reproduces_unequal_mode_mass():
    mixture = GaussianMixture()
    first = mixture.sample(10000, torch.Generator().manual_seed(8))
    second = mixture.sample(10000, torch.Generator().manual_seed(8))
    torch.testing.assert_close(first, second)
    modes = torch.cdist(first, mixture.means).argmin(1)
    frequencies = torch.bincount(modes, minlength=8) / len(first)
    torch.testing.assert_close(frequencies, mixture.weights, atol=0.015, rtol=0)


def test_bundled_digits_have_disjoint_reproducible_stratified_splits():
    splits = load_digits(split_seed=2026)
    again = load_digits(split_seed=2026)
    assert sum(len(getattr(splits, name)) for name in ["train", "validation", "test"]) == 1797
    assert splits.train.shape[1:] == (1, 8, 8)
    assert splits.train.min() == -1 and splits.train.max() == 1
    indices = splits.metadata["indices"]
    assert not set(indices["train"]) & set(indices["validation"])
    assert not set(indices["train"]) & set(indices["test"])
    assert not set(indices["validation"]) & set(indices["test"])
    for name in ["train", "validation", "test"]:
        assert torch.unique(getattr(splits, name + "_labels")).tolist() == list(range(10))
    assert again.metadata == splits.metadata


def test_missing_cifar_archive_has_actionable_error_without_implicit_download(tmp_path):
    with pytest.raises(FileNotFoundError, match="cifar-10-python.tar.gz"):
        load_cifar10(tmp_path)


def test_cifar_stratified_splits_have_representative_prefixes_and_reproducible_order(tmp_path, monkeypatch):
    import shortcuts.data as data_module

    # A small balanced archive with the official member layout exercises the
    # real loader offline. Only this fixture's expected checksum is substituted.
    archive = tmp_path / "cifar-10-python.tar.gz"
    labels = np.tile(np.arange(10), 200)
    pixels = np.zeros((len(labels), 3072), dtype=np.uint8)
    pixels[:, 0] = labels
    with tarfile.open(archive, "w:gz") as bundle:
        for name in [f"data_batch_{i}" for i in range(1, 6)] + ["test_batch"]:
            content = pickle.dumps({b"data": pixels, b"labels": labels.tolist()})
            member = tarfile.TarInfo(f"cifar-10-batches-py/{name}")
            member.size = len(content)
            bundle.addfile(member, io.BytesIO(content))
    monkeypatch.setattr(data_module, "CIFAR_MD5", hashlib.md5(archive.read_bytes()).hexdigest())
    splits = load_cifar10(tmp_path)
    assert torch.unique(splits.train_labels[:4096]).tolist() == list(range(10))
    assert torch.unique(splits.validation_labels[:512]).tolist() == list(range(10))
    assert splits.metadata == load_cifar10(tmp_path).metadata
    assert not set(splits.metadata["indices"]["train"]) & set(splits.metadata["indices"]["validation"])
    torch.testing.assert_close(splits.train[:, 0, 0, 0].long(), splits.train_labels)
