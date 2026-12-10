import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).parents[1]


def analyzer():
    spec = importlib.util.spec_from_file_location(
        "baseline_analysis", ROOT / "scripts/analyze_baseline_comparison.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_sampler_analysis_uses_paired_seed_differences_and_rejects_missing_or_unpaired_cells():
    analysis = analyzer()
    old = [{"dataset": "cifar10", "method": "meanflow", "seed": seed, "nfe": 1,
            "fid_official_test": score, "noise_sha256": "same"}
           for seed, score in enumerate([20.0, 10.0, 30.0])]
    new = [{**row, "method": "meanflow_original_time", "fid_official_test": score}
           for row, score in zip(old, [19.0, 8.0, 33.0])]
    summary, pairs = analysis.sampler_deltas(old, list(reversed(new)))
    assert [row["original_minus_project"] for row in pairs] == [-1, -2, 3]
    assert summary[0]["delta_mean"] == 0
    assert summary[0]["delta_std"] == pytest.approx(7 ** 0.5)
    assert summary[0]["original_wins"] == 2
    with pytest.raises(ValueError, match="paired|Missing"):
        analysis.sampler_deltas(old, new[:-1])
    new[0]["noise_sha256"] = "different"
    with pytest.raises(ValueError, match="noise"):
        analysis.sampler_deltas(old, new)


def test_independent_fid_uses_mean_shift_and_noncommuting_covariances():
    analysis = analyzer()
    a = np.array([[2.0, 0.3], [0.3, 1.0]])
    b = np.array([[1.0, 0.1], [0.1, 3.0]])
    assert analysis.independent_fid(np.zeros(2), a, np.array([3.0, 4.0]), a) == pytest.approx(25.0)
    # 2x2 identity: (tr sqrt(AB))^2 = tr(AB) + 2 sqrt(det(AB)).
    trace_root = np.sqrt(np.trace(a @ b) + 2 * np.sqrt(np.linalg.det(a @ b)))
    expected = np.trace(a + b) - 2 * trace_root
    assert analysis.independent_fid(np.zeros(2), a, np.zeros(2), b) == pytest.approx(expected)


def test_storage_audit_reads_native_cuda_tags_without_moving_tensors_to_gpu(tmp_path):
    analysis = analyzer()
    path = tmp_path / "checkpoint.pt"
    torch.save({"model": torch.ones(1)}, path)
    with pytest.raises(ValueError, match="CUDA"):
        analysis.check_cuda_storage(path)
    if not torch.cuda.is_available():
        pytest.skip("CUDA storage creation needs a GPU")
    torch.save({"model": torch.ones(1, device="cuda")}, path)
    assert analysis.check_cuda_storage(path) is True


def test_feature_diversity_detects_constant_outputs_and_has_reference_scale():
    analysis = analyzer()
    reference = np.diag([2.0, 3.0])
    assert analysis.feature_diversity(np.zeros((2, 2)), reference) == 0
    assert analysis.feature_diversity(reference, reference) == 1
    assert analysis.feature_diversity(0.5 * reference, reference) == 0.5


def test_report_describes_the_requested_study_without_historical_counts(tmp_path):
    analysis = analyzer()
    manifest = {"datasets": ["cifar10"], "methods": ["fm"], "seeds": [0],
                "steps_each": 2, "batch_size": 4,
                "inception_fid_plan": {"generated_count": 64, "reference_count": 64,
                                       "nfe": [1, 4], "batch_size": 4}}
    summary = [{"dataset": "cifar10", "method": "fm", "nfe": nfe, "runs": 1,
                "fid_mean": 20.0, "fid_std": 0.0, "feature_covariance_trace_ratio_mean": 0.9,
                "sampling_seconds_mean": 1.0} for nfe in [1, 4]]
    analysis.write_report(tmp_path, summary, [], {"count": 2, "maximum_absolute_error": 0},
                          [{"device": "cpu", "steps": 2}], manifest)
    report = (tmp_path / "comparison_report.md").read_text()
    assert "1 training" in report and "2 updates" in report and "64 generated" in report
    assert "30 new" not in report and "96 archived" not in report
    assert "± 0.00" not in report


def test_single_seed_variability_is_unavailable_and_plot_only_names_observed_datasets(tmp_path, monkeypatch):
    analysis = analyzer()
    old = {"dataset": "cifar10", "method": "meanflow", "seed": 0, "nfe": 1,
           "fid_official_test": 20.0, "noise_sha256": "same",
           "sampling_seconds": 1.0, "feature_covariance_trace_ratio": 0.9}
    new = {**old, "method": "meanflow_original_time", "fid_official_test": 18.0}
    summary = analysis.aggregate([old, new])
    deltas, _ = analysis.sampler_deltas([old], [new])
    assert all(row["fid_std"] is None for row in summary)
    assert deltas[0]["delta_std"] is None
    legends, errorbars = [], []
    original_legend = analysis.plt.Axes.legend
    original_errorbar = analysis.plt.Axes.errorbar

    def inspect_legend(axis, *args, **kwargs):
        legends.append(axis.get_legend_handles_labels()[1])
        return original_legend(axis, *args, **kwargs)

    def inspect_errorbar(axis, *args, **kwargs):
        errorbars.append(kwargs.get("yerr"))
        return original_errorbar(axis, *args, **kwargs)

    monkeypatch.setattr(analysis.plt.Axes, "legend", inspect_legend)
    monkeypatch.setattr(analysis.plt.Axes, "errorbar", inspect_errorbar)
    analysis.plot_results(tmp_path, summary, deltas)
    assert legends[-1] == ["cifar10"]
    assert all(value is None for value in errorbars)
    assert (tmp_path / "figures/sampler_deltas.png").exists()
