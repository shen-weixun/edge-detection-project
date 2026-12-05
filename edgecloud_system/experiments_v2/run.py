"""Run the five formal face-authentication offloading experiments."""

from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path
from typing import Any

from edgecloud.analysis import write_markdown_report, write_summary
from edgecloud.config import load_config
from edgecloud.e2_datasets import write_inventory
from edgecloud.runner import build_strategies, run_scenario, train_checkpoints

from .redesigned_plots import plot_redesigned_suite
from .redesigned_tables import write_redesigned_report, write_redesigned_tables
from .research_reporting import (
    write_calibration_provenance,
    write_face_validation_report,
    write_seed_statistics,
    write_training_protocol,
)
from .spec import FORMAL_STRATEGIES, five_experiments


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "default.json"
DEFAULT_OUTPUT = ROOT / "experiments_v2" / "results" / "e1_e5_heterogeneous"
# Reuse the already trained endpoint-model checkpoints unless --train is used.
# New training always writes fresh checkpoints inside the new output folder.
DEFAULT_DQN = ROOT / "experiments_v2" / "results" / "e1_e5_heterogeneous" / "checkpoints" / "dqn.pt"
DEFAULT_DDQN = ROOT / "experiments_v2" / "results" / "e1_e5_heterogeneous" / "checkpoints" / "ddqn.pt"


def _config() -> dict[str, Any]:
    config = load_config(DEFAULT_CONFIG)
    config = copy.deepcopy(config)
    config.setdefault("runtime", {})["excluded_strategies"] = ["api", "futurellm_mec", "greedy_oracle"]
    return config


def _write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("No task-level rows were produced")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _evaluation_seeds(args: argparse.Namespace) -> list[int]:
    raw = getattr(args, "seeds", None)
    if raw:
        values = [int(value.strip()) for value in str(raw).split(",") if value.strip()]
    else:
        values = [int(args.seed)]
    if not values:
        raise ValueError("At least one evaluation seed is required")
    if len(set(values)) != len(values):
        raise ValueError(f"Evaluation seeds must be unique: {values}")
    return values


def run(args: argparse.Namespace) -> Path:
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    config = _config()
    evaluation_seeds = _evaluation_seeds(args)

    dqn = Path(args.dqn) if args.dqn else DEFAULT_DQN
    ddqn = Path(args.ddqn) if args.ddqn else DEFAULT_DDQN
    if args.train:
        checkpoints = train_checkpoints(config, output / "checkpoints", algorithms=("dqn", "ddqn"))
        dqn, ddqn = checkpoints["dqn"], checkpoints["ddqn"]
    if not dqn.exists() or not ddqn.exists():
        raise FileNotFoundError("DQN and DDQN checkpoints are required; pass --train or --dqn/--ddqn")

    strategies = build_strategies(
        config,
        dqn_checkpoint=dqn,
        ddqn_checkpoint=ddqn,
        include_oracles=False,
        include_opensource=True,
        include_api=False,
        include_futurellm=False,
    )
    missing = [name for name in FORMAL_STRATEGIES if name not in strategies]
    if missing:
        raise RuntimeError(f"Formal strategies unavailable: {missing}")

    rows: list[dict[str, Any]] = []
    scenario_rows: list[dict[str, Any]] = []
    scenarios_per_seed: list[Any] = []
    for evaluation_seed in evaluation_seeds:
        scenarios = five_experiments(evaluation_seed, smoke=args.smoke)
        if args.exclude_e6:
            scenarios = [scenario for scenario in scenarios if scenario.experiment != "E6"]
        scenarios_per_seed.extend(scenarios)
        for scenario in scenarios:
            scenario_rows.append(
                {
                    "seed": evaluation_seed,
                    "experiment": scenario.experiment,
                    "scenario": scenario.name,
                    "task_count": len(scenario.tasks),
                    "metadata": json.dumps(dict(scenario.metadata), sort_keys=True),
                }
            )
            for strategy_name in FORMAL_STRATEGIES:
                rows.extend(run_scenario(scenario, strategy_name, strategies[strategy_name], config, evaluation_seed))

    task_csv = output / "task_results.csv"
    _write_rows(task_csv, rows)
    with (output / "scenario_index.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(scenario_rows[0].keys()))
        writer.writeheader()
        writer.writerows(scenario_rows)
    summary_csv = write_summary(rows, output / "summary.csv")
    write_markdown_report(task_csv, summary_csv, output / "report.md")
    plot_dir = output / "plots"
    redesigned_plots = plot_redesigned_suite(task_csv, plot_dir)
    redesigned_tables = write_redesigned_tables(task_csv, output / "tables_redesigned")
    redesigned_report = write_redesigned_report(task_csv, output / "redesigned_report_中文.md")
    statistics = write_seed_statistics(rows, output / "statistics")
    face_report = write_face_validation_report(
        rows,
        ROOT / "configs" / "face_benchmark.json",
        output / "face_validation_report_中文.md",
    )
    dataset_inventory = write_inventory(
        ROOT / "configs" / "e2_datasets.json",
        output / "e2_dataset_inventory",
        ROOT / "artifacts" / "face_data",
    )
    calibration_provenance = write_calibration_provenance(
        ROOT / "configs" / "face_benchmark.json",
        output / "face_calibration_provenance.json",
    )
    training_protocol = write_training_protocol(config, dqn, ddqn, output / "training_protocol_中文.md")

    config_snapshot = copy.deepcopy(config)
    config_snapshot["runtime"] = {
        "seed": evaluation_seeds[0],
        "evaluation_seeds": evaluation_seeds,
        "evaluation_seed_count": len(evaluation_seeds),
        "smoke": args.smoke,
        "exclude_e6": args.exclude_e6,
        "experiments": sorted({scenario.experiment for scenario in scenarios}),
        "dqn_checkpoint": str(dqn),
        "ddqn_checkpoint": str(ddqn),
        "formal_strategies": list(FORMAL_STRATEGIES),
        "excluded_strategies": ["api", "futurellm_mec", "greedy_oracle"],
        "face_benchmark": str(ROOT / "configs" / "face_benchmark.json"),
        "redesigned_plot_count": len(redesigned_plots),
        "plot_count": len(redesigned_plots),
        "redesigned_table_count": len(redesigned_tables),
        "redesigned_report": str(redesigned_report),
        "statistics": {key: str(value) for key, value in statistics.items()},
        "face_validation_report": str(face_report),
        "e2_dataset_inventory": {"json": str(dataset_inventory[0]), "report": str(dataset_inventory[1])},
        "calibration_provenance": str(calibration_provenance),
        "training_protocol": str(training_protocol),
        "table_count": len(redesigned_tables),
    }
    (output / "config_snapshot.json").write_text(json.dumps(config_snapshot, indent=2), encoding="utf-8")
    (output / "run_manifest.json").write_text(
        json.dumps(
            {
                "experiment_count": len({scenario.experiment for scenario in scenarios}),
                "experiments": sorted({scenario.experiment for scenario in scenarios}),
                "scenario_count": len(scenarios_per_seed),
                "scenario_count_per_seed": len(scenarios_per_seed) // len(evaluation_seeds),
                "task_row_count": len(rows),
                "strategies": list(FORMAL_STRATEGIES),
                "seed": evaluation_seeds[0],
                "evaluation_seeds": evaluation_seeds,
                "evaluation_seed_count": len(evaluation_seeds),
                "dqn_checkpoint": str(dqn),
                "ddqn_checkpoint": str(ddqn),
                "exclude_e6": args.exclude_e6,
                "excluded_strategies": ["api", "futurellm_mec", "greedy_oracle"],
                "table_count": len(redesigned_tables),
                "plot_count": len(redesigned_plots),
                "statistics": {key: str(value) for key, value in statistics.items()},
                "face_validation_report": str(face_report),
                "e2_dataset_inventory": {"json": str(dataset_inventory[0]), "report": str(dataset_inventory[1])},
                "calibration_provenance": str(calibration_provenance),
                "training_protocol": str(training_protocol),
                "plot_semantics": "Final reader-oriented plots: E1 bars, E2 measured quality bars, E3 four time traces with eight strategies, E4 load heatmaps, E5 reliability heatmaps.",
                "note": "This formal run evaluates local, edge, cloud, rule, state, DQN, DDQN and Smart EdgeOffload on the heterogeneous ESP32-S3-CAM/Orange-Pi-Zero-2/HP-t630 face-authentication workloads across E1-E5.",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the formal EdgeCloud experiments")
    parser.add_argument("--output", default="experiments_v2/results/e1_e5_heterogeneous")
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument(
        "--seeds",
        default=None,
        help="Comma-separated evaluation seeds, e.g. 20261128,20261129,20261130",
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--exclude-e6", action="store_true", help="Skip the face login/registration application experiment (default)")
    parser.add_argument("--include-e6", action="store_true", help="Explicitly include the deferred face application experiment")
    parser.add_argument("--train", action="store_true", help="Train fresh DQN and DDQN checkpoints")
    parser.add_argument("--dqn", default=None)
    parser.add_argument("--ddqn", default=None)
    args = parser.parse_args()
    args.exclude_e6 = not args.include_e6
    print(f"EXPERIMENTS={run(args)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
