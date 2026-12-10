"""Run or resume the declared comparison without silently overwriting configurations."""

import argparse
import json
from pathlib import Path

from shortcuts.evaluate import evaluate
from shortcuts.plotting import aggregate_results
from shortcuts.runtime import load_checkpoint, write_json
from shortcuts.train import train


def run_study(
    root: Path, config_paths: list[Path], methods: list[str], seeds: list[int],
    steps: int | None, n_samples: int, nfes: list[int], phase: str,
):
    plan = {"configs": [str(path) for path in config_paths], "methods": methods,
            "seeds": seeds, "steps_override": steps, "samples": n_samples, "nfe": nfes}
    plan_path = root / "reproduction_plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
        raise ValueError("Study configuration changed; use another output directory")
    write_json(plan_path, plan)
    for config_path in config_paths:
        base = json.loads(config_path.read_text())
        dataset_name = "toy" if base["dataset"] == "gmm" else base["dataset"]
        for method in methods:
            for seed in seeds:
                config = {**base, "method": method, "seed": seed}
                if steps is not None:
                    config["steps"] = steps
                output = root / dataset_name / method / f"seed_{seed}"
                checkpoint_path = output / "checkpoint.pt"
                state = load_checkpoint(checkpoint_path) if checkpoint_path.exists() else None
                if state is not None and state["config"] != config:
                    raise ValueError(f"Existing run configuration differs: {output}")
                if phase in {"train", "all"}:
                    resume = checkpoint_path if state is not None else None
                    if not resume or state["step"] < config["steps"]:
                        train(config, output, resume=resume)
                    print("Training complete:", output, flush=True)
                if phase in {"evaluate", "all"}:
                    # Direct checkpoint evaluation permits partial smoke runs. A
                    # declared comparison must use the complete common budget.
                    state = load_checkpoint(checkpoint_path)
                    if state["step"] != config["steps"]:
                        raise ValueError(f"Run is incomplete: {output}")
                    evaluate(checkpoint_path, n_samples=n_samples, nfes=nfes,
                             device=config["device"],
                             evaluator_path=root / "evaluators" / f"{dataset_name}.pt")
                    print("Evaluation complete:", output, flush=True)
    if phase in {"evaluate", "all"}:
        aggregate_results(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/reproduction"))
    parser.add_argument("--configs", type=Path, nargs="+",
                        default=[Path("configs/toy.json"), Path("configs/digits.json")])
    parser.add_argument("--methods", nargs="+", choices=["fm", "meanflow", "progressive", "adaptive"],
                        default=["fm", "meanflow", "progressive", "adaptive"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--steps", type=int)
    parser.add_argument("--samples", type=int, default=1024)
    parser.add_argument("--nfe", type=int, nargs="+", default=[1, 2, 4, 8, 16, 64])
    parser.add_argument("--phase", choices=["train", "evaluate", "all"], default="all")
    args = parser.parse_args()
    run_study(args.root, args.configs, args.methods, args.seeds, args.steps,
              args.samples, args.nfe, args.phase)


if __name__ == "__main__":
    main()
