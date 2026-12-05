"""Additional plots specific to the formal experiment suite."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from edgecloud.plotting import STRATEGY_COLORS, _color


def _rows(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _value(row: dict[str, Any], key: str) -> float:
    try:
        return float(row[key])
    except (KeyError, TypeError, ValueError):
        return float("nan")


def _meta(row: dict[str, Any]) -> dict[str, Any]:
    try:
        value = json.loads(row.get("metadata", "{}"))
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def _strategies(rows: list[dict[str, Any]]) -> list[str]:
    preferred = [
        "local", "edge", "cloud", "rule", "state", "dqn", "ddqn",
        "smart_edgeoffload",
    ]
    present = {row.get("strategy", "") for row in rows}
    return [name for name in preferred if name in present]


def _close(fig: Any, path: Path) -> Path:
    import matplotlib.pyplot as plt

    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def _mean(rows: list[dict[str, Any]], key: str) -> float:
    values = np.asarray([_value(row, key) for row in rows], dtype=float)
    values = values[np.isfinite(values)]
    return float(np.mean(values)) if len(values) else float("nan")


def plot_direct_comparisons(task_csv: str | Path, output_dir: str | Path) -> list[Path]:
    """Create reader-friendly ranked and trade-off charts for the active suite."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = _rows(task_csv)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    strategies = _strategies(rows)
    grouped = {name: [row for row in rows if row.get("strategy") == name] for name in strategies}
    stats = {}
    for name, group in grouped.items():
        latencies = np.asarray([_value(row, "end_to_end_ms") for row in group], dtype=float)
        latencies = latencies[np.isfinite(latencies)]
        stats[name] = {
            "mean": float(np.mean(latencies)),
            "p95": float(np.percentile(latencies, 95)),
            "miss": float(np.mean([1.0 - _value(row, "deadline_met") for row in group])),
            "decision": _mean(group, "decision_time_ms"),
        }
    paths: list[Path] = []
    metrics = (
        ("mean", "Mean end-to-end latency (lower is better)", "ms", True),
        ("p95", "P95 latency (lower is better)", "ms", True),
        ("miss", "Deadline miss rate (lower is better)", "rate", False),
        ("decision", "Decision time (lower is better)", "ms", True),
    )
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    for axis, (field, title, ylabel, log_y) in zip(axes.flat, metrics):
        ordered = sorted(strategies, key=lambda name: stats[name][field])
        values = [stats[name][field] for name in ordered]
        bars = axis.bar(range(len(ordered)), values, color=[_color(name) for name in ordered])
        axis.set_title(title)
        axis.set_ylabel(ylabel)
        axis.set_xticks(range(len(ordered)), [name.upper() for name in ordered], rotation=28, ha="right")
        if log_y:
            axis.set_yscale("log")
        if field == "miss":
            axis.set_ylim(0, min(1.0, max(values) * 1.25 + 0.01))
        for bar, value in zip(bars, values):
            label = f"{value * 100:.2f}%" if field == "miss" else f"{value:.1f}"
            axis.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), label, ha="center", va="bottom", fontsize=8, rotation=90)
        axis.grid(axis="y", alpha=0.25)
    paths.append(_close(fig, output / "v3_ranked_performance.png"))

    fig, ax = plt.subplots(figsize=(11, 7))
    for name in strategies:
        point = stats[name]
        ax.scatter(point["decision"], point["mean"], s=120, color=_color(name), label=name, edgecolor="black", linewidth=0.4)
        ax.annotate(name.upper(), (point["decision"], point["mean"]), xytext=(6, 5), textcoords="offset points", fontsize=9)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Decision time (ms, log scale)")
    ax.set_ylabel("Mean end-to-end latency (ms, log scale)")
    ax.set_title("Decision cost vs task performance: lower-right is usually better")
    ax.grid(alpha=0.25, which="both")
    ax.legend(ncol=2, fontsize=9)
    paths.append(_close(fig, output / "v3_latency_vs_decision_time.png"))
    return paths


def plot_training_history(history_json: str | Path, output_dir: str | Path) -> list[Path]:
    """Plot DQN/DDQN episode rewards when a fresh training run produced history."""
    history_path = Path(history_json)
    if not history_path.exists():
        return []
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    payload = json.loads(history_path.read_text(encoding="utf-8"))
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12, 6))
    for name in ("dqn", "ddqn"):
        values = np.asarray(payload.get(name, []), dtype=float)
        if not len(values):
            continue
        ax.plot(np.arange(1, len(values) + 1), values, alpha=0.22, color=_color(name))
        window = max(1, min(15, len(values) // 10))
        smooth = np.convolve(values, np.ones(window) / window, mode="valid")
        x = np.arange(window, len(values) + 1)
        ax.plot(x, smooth, linewidth=2.2, color=_color(name), label=f"{name.upper()} rolling mean")
    ax.set_title("DQN vs DDQN training reward (higher is better)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Mean episode reward")
    ax.grid(alpha=0.25)
    ax.legend()
    return [_close(fig, output / "v3_dqn_ddqn_training_reward.png")]


def _mean_ci(values: np.ndarray) -> tuple[float, float]:
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return float("nan"), 0.0
    mean = float(np.mean(values))
    if len(values) < 2:
        return mean, 0.0
    return mean, float(1.96 * np.std(values, ddof=1) / np.sqrt(len(values)))


def plot_mainstream_comparisons(task_csv: str | Path, output_dir: str | Path) -> list[Path]:
    """Create conventional charts that make numeric strategy gaps easy to read."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = _rows(task_csv)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    strategies = _strategies(rows)
    experiments = [f"E{i}" for i in range(1, 7) if any(row.get("experiment") == f"E{i}" for row in rows)]
    paths: list[Path] = []

    # 1. Conventional horizontal bars with 95% confidence intervals.
    stats: dict[str, dict[str, float]] = {}
    for strategy in strategies:
        group = [row for row in rows if row.get("strategy") == strategy]
        mean, ci = _mean_ci(np.asarray([_value(row, "end_to_end_ms") for row in group], dtype=float))
        finite = np.asarray([_value(row, "end_to_end_ms") for row in group], dtype=float)
        finite = finite[np.isfinite(finite)]
        p95 = float(np.percentile(finite, 95)) if len(finite) else float("nan")
        miss = float(np.mean([1.0 - _value(row, "deadline_met") for row in group]))
        stats[strategy] = {"mean": mean, "ci": ci, "p95": p95, "miss": miss}

    ordered = sorted(strategies, key=lambda name: stats[name]["mean"], reverse=True)
    fig, axes = plt.subplots(1, 3, figsize=(17, 7), gridspec_kw={"width_ratios": (1.25, 1.25, 1.0)})
    for axis, field, title, xlabel, percent in (
        (axes[0], "mean", "Mean latency", "milliseconds, lower is better", False),
        (axes[1], "p95", "P95 latency", "milliseconds, lower is better", False),
        (axes[2], "miss", "Deadline miss rate", "percent, lower is better", True),
    ):
        values = [stats[name][field] * (100.0 if percent else 1.0) for name in ordered]
        errors = [stats[name]["ci"] * (100.0 if percent else 1.0) if field == "mean" else 0.0 for name in ordered]
        y = np.arange(len(ordered))
        bars = axis.barh(y, values, xerr=errors if field == "mean" else None, color=[_color(name) for name in ordered], alpha=0.9, capsize=3)
        axis.set_yticks(y, [name.upper() for name in ordered])
        axis.set_title(title)
        axis.set_xlabel(xlabel)
        axis.grid(axis="x", alpha=0.25)
        for bar, value in zip(bars, values):
            axis.text(bar.get_width() + max(values) * 0.015, bar.get_y() + bar.get_height() / 2, f"{value:.2f}%" if percent else f"{value:.1f}", va="center", fontsize=8)
    fig.suptitle("E1-E5 overall comparison with 95% CI for mean latency", fontsize=14)
    paths.append(_close(fig, output / "v4_overall_bar_ci.png"))

    # 2. Normalized heatmap: 100 means the best strategy in that experiment.
    matrix = np.full((len(strategies), len(experiments)), np.nan)
    for col, experiment in enumerate(experiments):
        means = {}
        for strategy in strategies:
            group = [row for row in rows if row.get("experiment") == experiment and row.get("strategy") == strategy]
            means[strategy] = _mean(group, "end_to_end_ms") if group else np.nan
        best = np.nanmin(list(means.values()))
        for row_index, strategy in enumerate(strategies):
            matrix[row_index, col] = means[strategy] / max(best, 1e-9) * 100.0
    fig, ax = plt.subplots(figsize=(12, 7))
    image = ax.imshow(matrix, aspect="auto", cmap="YlOrRd", vmin=100.0, vmax=max(200.0, float(np.nanpercentile(matrix, 90))))
    ax.set_xticks(np.arange(len(experiments)), experiments)
    ax.set_yticks(np.arange(len(strategies)), [name.upper() for name in strategies])
    ax.set_title("Normalized latency heatmap: 100 = best in each experiment")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]
            ax.text(j, i, f"{value:.0f}", ha="center", va="center", fontsize=8, color="black" if value < 165 else "white")
    fig.colorbar(image, ax=ax, label="Latency index")
    paths.append(_close(fig, output / "v4_normalized_latency_heatmap.png"))

    # 3. Rank heatmap: more intuitive than a multi-line plot when rankings cross.
    ranks = np.full((len(strategies), len(experiments)), np.nan)
    for col, experiment in enumerate(experiments):
        pairs = []
        for strategy in strategies:
            group = [row for row in rows if row.get("experiment") == experiment and row.get("strategy") == strategy]
            pairs.append((strategy, _mean(group, "end_to_end_ms") if group else np.inf))
        for rank, (strategy, _) in enumerate(sorted(pairs, key=lambda item: item[1]), start=1):
            ranks[strategies.index(strategy), col] = rank
    fig, ax = plt.subplots(figsize=(12, 7))
    image = ax.imshow(ranks, aspect="auto", cmap="RdYlGn_r", vmin=1, vmax=len(strategies))
    ax.set_xticks(np.arange(len(experiments)), experiments)
    ax.set_yticks(np.arange(len(strategies)), [name.upper() for name in strategies])
    ax.set_title("Latency rank heatmap: rank 1 is best")
    for i in range(ranks.shape[0]):
        for j in range(ranks.shape[1]):
            ax.text(j, i, f"{int(ranks[i, j])}", ha="center", va="center", fontsize=9, color="black")
    fig.colorbar(image, ax=ax, ticks=range(1, len(strategies) + 1), label="Rank")
    paths.append(_close(fig, output / "v4_latency_rank_heatmap.png"))

    # 4. Empirical CDF: shows the full latency distribution, not only the mean.
    fig, ax = plt.subplots(figsize=(11, 7))
    for strategy in strategies:
        values = np.sort(np.asarray([_value(row, "end_to_end_ms") for row in rows if row.get("strategy") == strategy], dtype=float))
        values = values[np.isfinite(values)]
        if len(values) == 0:
            continue
        ax.plot(values, np.arange(1, len(values) + 1) / len(values), linewidth=2.0, label=strategy.upper(), color=_color(strategy))
    ax.set_xscale("log")
    ax.set_xlabel("End-to-end latency in ms (log scale)")
    ax.set_ylabel("Cumulative fraction of tasks")
    ax.set_title("Empirical CDF of task latency")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.25, which="both")
    ax.legend(ncol=2, fontsize=9)
    paths.append(_close(fig, output / "v4_latency_ecdf.png"))
    return paths


def plot_specialized(task_csv: str | Path, output_dir: str | Path) -> list[Path]:
    """Create comparison plots for the experiment families present in the CSV."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = _rows(task_csv)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    strategies = _strategies(rows)
    paths: list[Path] = []

    present_experiments = {row.get("experiment") for row in rows}
    experiments = [f"E{i}" for i in range(1, 7) if f"E{i}" in present_experiments]
    if not experiments:
        raise ValueError("No formal experiment families found")
    fig, axes = plt.subplots(2, 1, figsize=(16, 11), sharex=True)
    x = np.arange(len(experiments))
    for strategy in strategies:
        latency, miss = [], []
        for experiment in experiments:
            group = [row for row in rows if row.get("experiment") == experiment and row.get("strategy") == strategy]
            latency.append(_mean(group, "end_to_end_ms"))
            miss.append(float(np.mean([1.0 - _value(row, "deadline_met") for row in group])) if group else np.nan)
        axes[0].plot(x, latency, marker="o", label=strategy, color=_color(strategy))
        axes[1].plot(x, miss, marker="o", label=strategy, color=_color(strategy))
    family_label = "six-experiment" if len(experiments) == 6 else "E1-E5"
    axes[0].set_title(f"{family_label} comparison: mean end-to-end latency")
    axes[0].set_ylabel("Mean latency (ms)")
    axes[0].set_yscale("log")
    axes[1].set_title(f"{family_label} comparison: deadline miss rate")
    axes[1].set_ylabel("Deadline miss rate")
    axes[1].set_ylim(0, 1)
    axes[1].set_xticks(x, experiments)
    axes[1].set_xlabel("Experiment family")
    axes[0].legend(ncol=5, fontsize=8)
    for axis in axes:
        axis.grid(alpha=0.25)
    comparison_name = "v2_six_experiment_comparison.png" if len(experiments) == 6 else "v2_e1_e5_comparison.png"
    paths.append(_close(fig, output / comparison_name))

    e5 = [row for row in rows if row.get("experiment") == "E5"]
    e5_scenarios = list(dict.fromkeys(row.get("scenario", "") for row in e5))
    fig, axes = plt.subplots(2, 1, figsize=(16, 11), sharex=True)
    x = np.arange(len(e5_scenarios))
    for strategy in strategies:
        latency, miss = [], []
        for scenario in e5_scenarios:
            group = [row for row in e5 if row.get("scenario") == scenario and row.get("strategy") == strategy]
            latency.append(_mean(group, "end_to_end_ms"))
            miss.append(float(np.mean([1.0 - _value(row, "deadline_met") for row in group])) if group else np.nan)
        axes[0].plot(x, latency, marker="o", label=strategy, color=_color(strategy))
        axes[1].plot(x, miss, marker="o", label=strategy, color=_color(strategy))
    axes[0].set_title("E5: DDQN cross-environment generalization")
    axes[0].set_ylabel("Mean latency (ms)")
    axes[0].set_yscale("log")
    axes[1].set_title("E5: deadline miss under distribution shift")
    axes[1].set_ylabel("Deadline miss rate")
    axes[1].set_ylim(0, 1)
    axes[1].set_xticks(x, e5_scenarios, rotation=35, ha="right")
    axes[1].set_xlabel("Held-out workload / environment")
    axes[0].legend(ncol=5, fontsize=8)
    for axis in axes:
        axis.grid(alpha=0.25)
    paths.append(_close(fig, output / "v2_e5_generalization.png"))

    if "E6" in present_experiments:
        e6 = [row for row in rows if row.get("experiment") == "E6"]
        e6_scenarios = list(dict.fromkeys(row.get("scenario", "") for row in e6))
        fig, axes = plt.subplots(2, 1, figsize=(16, 11), sharex=True)
        x = np.arange(len(e6_scenarios))
        for strategy in strategies:
            latency, miss = [], []
            for scenario in e6_scenarios:
                group = [row for row in e6 if row.get("scenario") == scenario and row.get("strategy") == strategy]
                latency.append(_mean(group, "end_to_end_ms"))
                miss.append(float(np.mean([1.0 - _value(row, "deadline_met") for row in group])) if group else np.nan)
            axes[0].plot(x, latency, marker="o", label=strategy, color=_color(strategy))
            axes[1].plot(x, miss, marker="o", label=strategy, color=_color(strategy))
        axes[0].set_title("E6: face login / registration application latency")
        axes[0].set_ylabel("Mean latency (ms)")
        axes[0].set_yscale("log")
        axes[1].set_title("E6: application deadline miss rate")
        axes[1].set_ylabel("Deadline miss rate")
        axes[1].set_ylim(0, 1)
        axes[1].set_xticks(x, e6_scenarios, rotation=35, ha="right")
        axes[1].set_xlabel("Face application scenario")
        axes[0].legend(ncol=5, fontsize=8)
        for axis in axes:
            axis.grid(alpha=0.25)
        paths.append(_close(fig, output / "v2_e6_face_application.png"))

        # Component breakdown for E6 makes registration synchronization visible.
        fig, ax = plt.subplots(figsize=(15, 7))
        bottom = np.zeros(len(e6_scenarios))
        for field, label, color in (
            ("decision_time_ms", "decision", "#adb5bd"),
            ("transfer_ms", "transfer", "#457b9d"),
            ("queue_wait_ms", "queue", "#f4a261"),
            ("compute_ms", "compute", "#2a9d8f"),
        ):
            values = []
            for scenario in e6_scenarios:
                group = [row for row in e6 if row.get("scenario") == scenario]
                values.append(_mean(group, field))
            values = np.nan_to_num(np.asarray(values), nan=0.0)
            ax.bar(e6_scenarios, values, bottom=bottom, label=label, color=color)
            bottom += values
        ax.set_title("E6: face application latency component breakdown")
        ax.set_ylabel("Mean milliseconds")
        ax.tick_params(axis="x", rotation=35)
        ax.legend()
        paths.append(_close(fig, output / "v2_e6_component_breakdown.png"))

    # Face-specific metrics are kept separate from system success: rejecting
    # an impostor is a correct security result, while a timeout is a system
    # failure.  These charts use real InsightFace/LFW-calibrated task metadata.
    face = [row for row in rows if row.get("application") == "face" and row.get("operation") == "login"]
    if face:
        auth_stats: dict[str, dict[str, float]] = {}
        for strategy in strategies:
            group = [row for row in face if row.get("strategy") == strategy]
            genuine = np.asarray([_value(row, "is_genuine") for row in group], dtype=float)
            accepted = np.asarray([_value(row, "authentication_accepted") for row in group], dtype=float)
            success = np.asarray([_value(row, "authentication_success") for row in group], dtype=float)
            auth_stats[strategy] = {
                "far": float(np.mean(accepted[genuine == 0])) if np.any(genuine == 0) else 0.0,
                "fnmr": float(1.0 - np.mean(accepted[genuine == 1])) if np.any(genuine == 1) else 0.0,
                "auth_failure": float(1.0 - np.mean(success)) if len(success) else 0.0,
            }
        fig, axes = plt.subplots(1, 3, figsize=(17, 6))
        for axis, field, title in (
            (axes[0], "far", "False Accept Rate (FAR)"),
            (axes[1], "fnmr", "False Non-Match Rate (FNMR)"),
            (axes[2], "auth_failure", "Authentication/system failure"),
        ):
            values = [auth_stats[name][field] * 100.0 for name in strategies]
            bars = axis.bar(np.arange(len(strategies)), values, color=[_color(name) for name in strategies])
            axis.set_title(title)
            axis.set_ylabel("Percent")
            axis.set_xticks(np.arange(len(strategies)), [name.upper() for name in strategies], rotation=40, ha="right")
            axis.grid(axis="y", alpha=0.25)
            for bar, value in zip(bars, values):
                axis.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{value:.2f}", ha="center", va="bottom", fontsize=7, rotation=90)
        fig.suptitle("1:N face identification metrics: security errors separated from system failures")
        paths.append(_close(fig, output / "v5_face_authentication_metrics.png"))

        # Cloud vector-search cost as registry size grows.  Each task carries
        # the real benchmark's calibrated search profile and selected size.
        registry_sizes = sorted({int(_value(row, "registry_size")) for row in rows if _value(row, "registry_size") > 0})
        if registry_sizes:
            fig, ax = plt.subplots(figsize=(11, 6))
            for strategy in strategies:
                means = []
                for size in registry_sizes:
                    group = [row for row in rows if row.get("strategy") == strategy and int(_value(row, "registry_size")) == size]
                    means.append(_mean(group, "post_inference_ms"))
                ax.plot(registry_sizes, means, marker="o", linewidth=2.0, label=strategy.upper(), color=_color(strategy))
            ax.set_xscale("log")
            ax.set_xlabel("Cloud registry size (number of templates)")
            ax.set_ylabel("Mean matching/database/response ms")
            ax.set_title("1:N identification post-inference cost by Cloud registry size")
            ax.grid(alpha=0.25, which="both")
            ax.legend(ncol=3, fontsize=8)
            paths.append(_close(fig, output / "v5_face_registry_scaling.png"))

    manifest = {
        "input": str(Path(task_csv)),
        "figure_count": len(paths),
        "figures": [path.name for path in paths],
        "note": "Specialized charts for the experiment families present in the run; common charts are generated by edgecloud.plotting.",
    }
    (output / "v2_plot_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return paths
