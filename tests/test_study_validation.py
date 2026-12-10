import copy

import pytest

from shortcuts.study_validation import validate_study_rows


@pytest.mark.parametrize("problem", ["duplicate", "missing", "seed", "nfe"])
def test_frozen_study_requires_exact_raw_cells(problem):
    manifest = {"datasets": ["cifar10"], "methods": ["fm"], "seeds": [0, 1, 2]}
    rows = [{"dataset": "cifar10", "method": "fm", "seed": seed, "nfe": nfe}
            for seed in [0, 1, 2] for nfe in [1, 4]]
    validate_study_rows(rows, manifest, [1, 4])
    validate_study_rows(rows[:1], manifest, [1, 4], complete=False)
    invalid = copy.deepcopy(rows)
    if problem == "duplicate":
        invalid[-1] = invalid[0]
    elif problem == "missing":
        invalid.pop()
    elif problem == "seed":
        invalid[-1]["seed"] = 3
    else:
        invalid[-1]["nfe"] = 64
    with pytest.raises(ValueError, match="comparison"):
        validate_study_rows(invalid, manifest, [1, 4])


@pytest.mark.parametrize("problem", ["duplicate", "missing", "nfe", "runs"])
def test_final_summary_requires_exact_cells_and_seed_count(problem):
    manifest = {"datasets": ["cifar10"], "methods": ["fm"], "seeds": [0, 1, 2]}
    rows = [{"dataset": "cifar10", "method": "fm", "nfe": nfe, "runs": 3} for nfe in [1, 4]]
    validate_study_rows(rows, manifest, [1, 4], aggregated=True)
    if problem == "duplicate":
        rows[1] = rows[0]
    elif problem == "missing":
        rows.pop()
    elif problem == "nfe":
        rows[1]["nfe"] = 64
    else:
        rows[1]["runs"] = 2
    with pytest.raises(ValueError, match="comparison"):
        validate_study_rows(rows, manifest, [1, 4], aggregated=True)
