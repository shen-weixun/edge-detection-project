"""Command line interface for the experiment lab."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
import sys

from .analysis import read_rows, write_markdown_report, write_summary
from .calibration import calibrate
from .config import load_config, node_configs
from .exploration import run_exploration
from .core import OffloadingSimulator
from .plotting import plot_experiment_suite, plot_summary
from .runner import run_suite, train_checkpoints
from .strategies import (
    FixedStrategy,
    RuleStrategy,
    StateCostStrategy,
    build_api_strategy,
)
from .workloads import all_scenarios


def _default_config_path() -> Path:
    return Path(__file__).resolve().parents[2] / "configs" / "default.json"


def _load(path: str | None) -> dict:
    return load_config(path or _default_config_path())


def _quick_config(config: dict) -> dict:
    result = copy.deepcopy(config)
    result.setdefault("training", {}).update(
        {"episodes": 8, "tasks_per_episode": 20, "batch_size": 16, "warmup_steps": 32, "epsilon_decay_steps": 400}
    )
    return result


def validate_project(config: dict) -> None:
    # Validation must remain offline and deterministic even when the selected
    # research config points at a live OpenAI-compatible endpoint.
    validation_config = copy.deepcopy(config)
    validation_config.setdefault("api", {})["backend"] = "mock"
    scenarios = all_scenarios(int(config["simulation"]["seed"]), smoke=True)
    simulator = OffloadingSimulator(node_configs(validation_config))
    task = scenarios[0].tasks[0]
    observation = simulator.observe(task)
    assert observation.vector().ndim == 1 and observation.vector().size > 10
    strategies = [
        FixedStrategy("local", "local"),
        FixedStrategy("edge", "edge"),
        FixedStrategy("cloud", "cloud"),
        RuleStrategy(),
        StateCostStrategy(),
        build_api_strategy(validation_config),
    ]
    for strategy in strategies:
        rows = simulator.run(scenarios[0].tasks, strategy)
        assert rows and all(row.task_id for row in rows)
    print(f"VALIDATION_OK scenarios={len(scenarios)} observation_dim={observation.vector().size}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="EdgeCloud offloading experiment lab")
    parser.add_argument("--config", default=None, help="Path to JSON configuration")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("validate", help="Run dependency-light consistency checks")

    train = sub.add_parser("train", help="Train DQN and DDQN on the train workload")
    train.add_argument("--output", default="artifacts/checkpoints")
    train.add_argument("--quick", action="store_true")

    run = sub.add_parser("run", help="Run E1-E5 scenarios")
    run.add_argument("--output", default="results")
    run.add_argument("--smoke", action="store_true")
    run.add_argument("--dqn", default=None, help="DQN checkpoint")
    run.add_argument("--ddqn", default=None, help="DDQN checkpoint")
    run.add_argument("--strategies", default=None, help="Comma-separated strategy names")
    run.add_argument("--offline-oracle", action="store_true", help="Include small-horizon offline oracle")
    run.add_argument(
        "--opensource",
        action="store_true",
        help="Include pinned GitHub reference adapters (futurellm-mec and smart-edgeoffload)",
    )

    all_cmd = sub.add_parser("all", help="Train, evaluate, summarize and plot")
    all_cmd.add_argument("--output", default="results/all")
    all_cmd.add_argument("--quick", action="store_true")
    all_cmd.add_argument("--no-plots", action="store_true")
    all_cmd.add_argument("--opensource", action="store_true")

    report = sub.add_parser("report", help="Aggregate an existing task_results.csv")
    report.add_argument("--input", required=True)
    report.add_argument("--output", default=None)
    report.add_argument("--plots", action="store_true")

    plot = sub.add_parser("plot", help="Generate the complete experiment plot suite from task-level CSV")
    plot.add_argument("--input", required=True, help="Task-level result CSV")
    plot.add_argument("--output", default=None, help="Plot output directory")
    plot.add_argument("--summary", default=None, help="Optional summary CSV for provenance")

    calibration = sub.add_parser("calibrate", help="Summarize cleaned trace/benchmark CSVs")
    calibration.add_argument("--output", default="artifacts/calibration.json")
    calibration.add_argument("--network-csv", default=None)
    calibration.add_argument("--cpu-csv", default=None)
    calibration.add_argument("--benchmark-csv", default=None)

    sweep = sub.add_parser("sweep", help="Run a large auditable exploratory sweep")
    sweep.add_argument("--output", default="results/exploration_20261129")
    sweep.add_argument("--dqn", default=None, help="DQN checkpoint")
    sweep.add_argument("--ddqn", default=None, help="DDQN checkpoint")
    sweep.add_argument("--limit", type=int, default=None, help="Run only the first N generated cases")
    sweep.add_argument("--seed", type=int, default=20261129)
    sweep.add_argument("--random-samples", type=int, default=100)
    sweep.add_argument(
        "--opensource",
        action="store_true",
        help="Include pinned GitHub reference adapters in every sweep case",
    )

    args = parser.parse_args(argv)
    config = _load(args.config)
    if args.command == "validate":
        validate_project(config)
        return 0
    if args.command == "train":
        if args.quick:
            config = _quick_config(config)
        checkpoints = train_checkpoints(config, args.output)
        for name, path in checkpoints.items():
            print(f"{name.upper()}_CHECKPOINT={path}")
        return 0
    if args.command == "run":
        scenarios = all_scenarios(int(config["simulation"]["seed"]), smoke=args.smoke)
        selected = args.strategies.split(",") if args.strategies else None
        path = run_suite(
            config,
            args.output,
            scenarios=scenarios,
            strategy_names=selected,
            dqn_checkpoint=args.dqn,
            ddqn_checkpoint=args.ddqn,
            include_offline_oracle=args.offline_oracle,
            include_opensource=args.opensource,
        )
        summary = write_summary(read_rows(path), Path(args.output) / "summary.csv")
        write_markdown_report(path, summary, Path(args.output) / "report.md")
        print(f"RESULTS={path}")
        return 0
    if args.command == "all":
        if args.quick:
            config = _quick_config(config)
        checkpoint_dir = Path(args.output) / "checkpoints"
        checkpoints = train_checkpoints(config, checkpoint_dir)
        scenarios = all_scenarios(int(config["simulation"]["seed"]), smoke=args.quick)
        results = run_suite(
            config,
            args.output,
            scenarios=scenarios,
            dqn_checkpoint=checkpoints["dqn"],
            ddqn_checkpoint=checkpoints["ddqn"],
            include_opensource=args.opensource,
        )
        summary = write_summary(read_rows(results), Path(args.output) / "summary.csv")
        write_markdown_report(results, summary, Path(args.output) / "report.md")
        if not args.no_plots:
            try:
                plot_experiment_suite(results, Path(args.output) / "plots", summary)
            except RuntimeError as exc:
                print(f"PLOTS_SKIPPED: {exc}")
        print(f"RESULTS={results}")
        return 0
    if args.command == "report":
        input_path = Path(args.input)
        output_dir = Path(args.output) if args.output else input_path.parent
        summary = write_summary(read_rows(input_path), output_dir / "summary.csv")
        write_markdown_report(input_path, summary, output_dir / "report.md")
        if args.plots:
            plot_experiment_suite(input_path, output_dir / "plots", summary)
        print(f"SUMMARY={summary}")
        return 0
    if args.command == "plot":
        input_path = Path(args.input)
        output_dir = Path(args.output) if args.output else input_path.parent / "plots"
        generated = plot_experiment_suite(input_path, output_dir, args.summary)
        print(f"PLOTS={output_dir} count={len(generated)}")
        return 0
    if args.command == "calibrate":
        if not any((args.network_csv, args.cpu_csv, args.benchmark_csv)):
            parser.error("calibrate requires at least one of --network-csv, --cpu-csv, --benchmark-csv")
        path = calibrate(
            args.output,
            network_csv=args.network_csv,
            cpu_csv=args.cpu_csv,
            benchmark_csv=args.benchmark_csv,
            source_notes={"note": "Record the original source URL, date, filters and units here."},
        )
        print(f"CALIBRATION={path}")
        return 0
    if args.command == "sweep":
        path = run_exploration(
            config,
            args.output,
            dqn_checkpoint=args.dqn,
            ddqn_checkpoint=args.ddqn,
            limit=args.limit,
            seed=args.seed,
            random_samples=args.random_samples,
            include_opensource=args.opensource,
        )
        print(f"EXPLORATION={path}")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

