import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import scipy.linalg
import torch

from shortcuts.inception_fid import fid_from_moments, image_bytes, load_detector, moments


def test_inception_byte_conversion_is_explicit_and_repeats_grayscale():
    images = torch.tensor([[[[-2.0, -1.0, 0.0, 1.0, 2.0]]]])
    converted = image_bytes(images)
    assert converted.dtype == torch.uint8 and converted.shape == (1, 3, 1, 5)
    assert converted[0, 0, 0].tolist() == [0, 0, 128, 255, 255]
    torch.testing.assert_close(converted[:, 0], converted[:, 1])
    assert images[0, 0, 0, 0] == -2  # No mutation of raw quantitative outputs.


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf")])
def test_inception_rejects_nonfinite_pixels_instead_of_hiding_them_in_bytes(invalid):
    with pytest.raises(ValueError, match="finite"):
        image_bytes(torch.tensor([[[[invalid, 0.0]]]]))


def test_population_feature_moments_and_singular_fid_have_known_values():
    features = np.array([[-1.0, 0.0], [1.0, 0.0]])
    mean, covariance = moments(features)
    np.testing.assert_allclose(mean, [0, 0])
    np.testing.assert_allclose(covariance, [[1, 0], [0, 0]])
    other_mean, other_covariance = moments(2 * features)
    assert fid_from_moments(mean, covariance, other_mean, other_covariance) == pytest.approx(1.0)
    assert fid_from_moments(mean, covariance, mean, covariance) == pytest.approx(0.0, abs=1e-10)


def test_fid_mean_translation_has_known_squared_distance():
    mean, covariance = moments(np.array([[-1.0, 0.0], [1.0, 0.0], [0, 1], [0, -1]]))
    assert fid_from_moments(mean, covariance, mean + [3, 4], covariance) == pytest.approx(25.0)


def test_psd_fid_matches_independent_matrix_square_root_for_noncommuting_covariances():
    generator = np.random.default_rng(93)
    a = generator.normal(size=(100, 7))
    b = generator.normal(size=(90, 7)) @ generator.normal(size=(7, 7)) + 0.8
    mean_a, cov_a = moments(a)
    mean_b, cov_b = moments(b)
    reference = (np.square(mean_a - mean_b).sum() + np.trace(cov_a + cov_b)
                 - 2 * np.trace(scipy.linalg.sqrtm(cov_a @ cov_b)).real)
    assert fid_from_moments(mean_a, cov_a, mean_b, cov_b) == pytest.approx(reference, rel=1e-9)


def test_fid_rejects_nonfinite_features_and_mismatched_dimensions():
    with pytest.raises(ValueError, match="finite"):
        moments(np.array([[np.nan], [1.0]]))
    with pytest.raises(ValueError, match="dimensions"):
        fid_from_moments(np.zeros(2), np.eye(2), np.zeros(3), np.eye(3))


def test_detector_refuses_modified_bytes_before_deserialization(tmp_path):
    path = tmp_path / "model.pt"
    path.write_bytes(b"not the pinned detector")
    with pytest.raises(ValueError, match="checksum"):
        load_detector(path, device="cpu")


def test_detector_download_is_opt_in(tmp_path):
    with pytest.raises(FileNotFoundError, match="download"):
        load_detector(tmp_path / "missing.pt", device="cpu")


@pytest.mark.parametrize("changed", ["evaluation_source_sha256", "generated_image_protocol", "noise"])
def test_fid_aggregation_rejects_mixed_evaluation_protocols(tmp_path, changed):
    spec = importlib.util.spec_from_file_location("inception_driver", Path("scripts/evaluate_inception.py"))
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    protocol = {
        "dataset": "cifar10", "training_step": 50000, "generated_count": 10000,
        "reference": {"count": 10000, "split": "official_test", "source": "verified"},
        "batch_size": 64, "noise_seed": 123456, "device": "cuda", "torch": "recorded",
        "sampling_parameters": "EMA", "solver": "Euler", "covariance": "population, float64",
        "generated_image_protocol": "clip to uint8", "evaluation_source_sha256": {"metric": "original"},
        "nfe": [1],
    }
    folders = []
    for seed, score in enumerate([10.0, 12.0]):
        folder = tmp_path / "cifar10/meanflow" / f"seed_{seed}/evaluation"
        folder.mkdir(parents=True)
        row = {"dataset": "cifar10", "method": "meanflow", "seed": seed, "nfe": 1,
               "training_step": 50000, "generated_count": 10000, "reference_count": 10000,
               "detector_sha256": "pinned", "fid_official_test": score, "sampling_seconds": 1.0,
               "noise_sha256": "paired"}
        (folder / "inception_protocol.json").write_text(json.dumps({
            **protocol, "method": "meanflow", "seed": seed, "checkpoint_sha256": str(seed),
        }))
        (folder / "inception_fid.json").write_text(json.dumps([row]))
        folders.append(folder)
    rows = driver.summarize(tmp_path)
    assert rows[0]["fid_mean"] == 11.0 and rows[0]["fid_std"] == pytest.approx(2 ** 0.5)
    if changed == "noise":
        path = folders[1] / "inception_fid.json"
        rows = json.loads(path.read_text())
        rows[0]["noise_sha256"] = "different"
        path.write_text(json.dumps(rows))
    else:
        path = folders[1] / "inception_protocol.json"
        modified = json.loads(path.read_text())
        modified[changed] = {"metric": "changed"} if changed == "evaluation_source_sha256" else "unclipped"
        path.write_text(json.dumps(modified))
    with pytest.raises(ValueError, match="protocol|noise"):
        driver.summarize(tmp_path)


@pytest.mark.parametrize("changed_module", ["flow.py", "models.py"])
def test_partial_fid_refuses_changed_generator_implementation(tmp_path, monkeypatch, changed_module):
    from shortcuts.data import DatasetSplits
    from shortcuts.models import build_model
    from shortcuts.runtime import save_checkpoint

    spec = importlib.util.spec_from_file_location("inception_driver", Path("scripts/evaluate_inception.py"))
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    # Replace only the external dataset boundary; exercise real generation,
    # byte conversion, feature moments, saved progress and protocol checking.
    pixels = torch.arange(4 * 3 * 4 * 4, dtype=torch.int64).remainder(256).to(torch.uint8)
    pixels = pixels.reshape(4, 3, 4, 4)
    labels = torch.zeros(4, dtype=torch.int64)
    dataset = DatasetSplits(pixels, pixels, pixels, labels, labels, labels,
                            {"dataset": "cifar10", "source_sha256": "offline-fixture"})
    monkeypatch.setattr(driver, "load_dataset", lambda config: dataset)

    class TinyDetector(torch.nn.Module):
        def forward(self, images, return_features=True):
            flat = images.float().flatten(1)
            return torch.stack((flat.mean(1), flat.std(1)), dim=1)

    config = {"dataset": "cifar10", "method": "meanflow", "seed": 0, "steps": 1,
              "model": {"kind": "mlp", "shape": [3, 4, 4], "hidden": 8, "depth": 1}}
    checkpoint = tmp_path / "checkpoint.pt"
    save_checkpoint(checkpoint, {"config": config, "step": 1,
                                "ema": build_model(config["model"]).state_dict(),
                                "dataset_metadata": dataset.metadata})
    output = tmp_path / "evaluation"
    arguments = (checkpoint, output, tmp_path / "reference", TinyDetector(),
                 4, 4, [1, 4], torch.device("cpu"), 2)
    driver.evaluate_checkpoint(*arguments)
    result_path = output / "inception_fid.json"
    result_path.write_text(json.dumps(json.loads(result_path.read_text())[:1]))
    before = result_path.read_bytes()
    source = dict(getattr(driver, "GENERATOR_SOURCE_SHA256", {}))
    source[changed_module] = "a different loaded implementation"
    monkeypatch.setattr(driver, "GENERATOR_SOURCE_SHA256", source, raising=False)
    with pytest.raises(ValueError, match="protocol changed"):
        driver.evaluate_checkpoint(*arguments)
    assert result_path.read_bytes() == before
