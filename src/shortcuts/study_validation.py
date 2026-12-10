"""Check result identities against the frozen image-study comparison cells."""

from itertools import product


def validate_study_rows(rows, manifest, nfes, *, aggregated=False, complete=True):
    keys = ("dataset", "method", "nfe") if aggregated else ("dataset", "method", "seed", "nfe")
    dimensions = [manifest["datasets"], manifest["methods"]]
    if not aggregated:
        dimensions.append(manifest["seeds"])
    expected = set(product(*dimensions, nfes))
    cells = [tuple(row[key] for key in keys) for row in rows]
    observed = set(cells)
    if len(cells) != len(observed):
        raise ValueError("Duplicate comparison cells")
    if observed - expected:
        raise ValueError(f"Unexpected comparison cells: {sorted(observed - expected)}")
    if complete and expected - observed:
        raise ValueError(f"Missing comparison cells: {sorted(expected - observed)}")
    if aggregated and any(row["runs"] != len(manifest["seeds"]) for row in rows):
        raise ValueError("Final comparison summary has an incomplete training-seed count")
