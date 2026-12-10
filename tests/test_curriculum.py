import torch

from shortcuts.curriculum import GapCurriculum, sample_times


def test_fixed_meanflow_keeps_uniform_gap_bins():
    curriculum = GapCurriculum("meanflow")
    torch.testing.assert_close(curriculum.probabilities(0, 100), torch.ones(5) / 5)
    torch.testing.assert_close(curriculum.probabilities(99, 100), torch.ones(5) / 5)


def test_progressive_starts_with_short_gap_preference_then_becomes_uniform():
    curriculum = GapCurriculum("progressive")
    early, late = curriculum.probabilities(0, 100), curriculum.probabilities(100, 100)
    assert early[0] > early[-1] > 0
    torch.testing.assert_close(late, torch.ones(5) / 5)


def test_adaptive_does_not_accept_zero_defect_when_diagonal_fit_is_bad():
    curriculum = GapCurriculum("adaptive", patience=2)
    curriculum.update(2.0, [0.0] * 5)
    for _ in range(4):
        curriculum.update(2.0, [0.0] * 5)
    assert curriculum.level == 0
    assert (curriculum.probabilities(0, 100) > 0).all()


def test_adaptive_requires_both_readiness_conditions_and_serializes_state():
    curriculum = GapCurriculum("adaptive", patience=2)
    curriculum.update(2.0, [0.1] * 5)
    for _ in range(4):
        curriculum.update(0.5, [10.0] * 5)
    assert curriculum.level == 0
    for _ in range(12):
        curriculum.update(0.5, [0.01] * 5)
    assert curriculum.level > 0
    state = curriculum.state_dict()
    restored = GapCurriculum("adaptive", patience=2)
    restored.load_state_dict(state)
    assert restored.state_dict() == state
    torch.testing.assert_close(restored.probabilities(4, 100), curriculum.probabilities(4, 100))


def test_time_sampler_returns_legal_continuous_intervals_and_retains_grounding():
    generator = torch.Generator().manual_seed(10)
    r, t, bins = sample_times(1024, torch.ones(5) / 5, 0.25, generator, "cpu")
    assert ((r >= 0) & (r <= t) & (t <= 1)).all()
    assert ((r == t).float().mean() - 0.25).abs() < 0.01
    assert (bins < 0).sum() == (r == t).sum()
    assert torch.unique(bins[bins >= 0]).tolist() == [0, 1, 2, 3, 4]


def test_fm_time_sampler_has_only_diagonal_examples():
    r, t, bins = sample_times(32, torch.ones(5) / 5, 1, torch.Generator().manual_seed(0), "cpu")
    torch.testing.assert_close(r, t)
    assert (bins == -1).all()
