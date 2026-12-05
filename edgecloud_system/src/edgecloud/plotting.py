"""Reproducible plots for task-level edge-cloud experiments.

The plotting layer intentionally reads CSV only. It therefore works with both
the formal E1-E5 runner output and the larger exploratory sweep output.
Every generated figure is registered in ``plot_manifest.json`` with a short
purpose so a future report can select figures without guessing what a file
means.
"""

from __future__ import annotations

from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np


STRATEGY_ORDER = (
    "edge", "cloud", "rule", "state", "dqn", "ddqn", "smart_edgeoffload",
    "local", "api", "futurellm_mec", "greedy_oracle", "offline_oracle",
)

STRATEGY_COLORS = {
    # Deliberately high-contrast, color-blind-aware-ish categorical palette.
    # The seven formal strategies are red/orange/yellow/green/blue/purple/teal
    # so they remain distinct in bars, lines and heatmap annotations.
    "local": "#7f7f7f", "edge": "#D7191C", "cloud": "#FF8C00",
    "rule": "#F2C14E", "state": "#2CA25F", "dqn": "#1F77B4",
    "ddqn": "#6A3D9A", "api": "#E66101", "futurellm_mec": "#984EA3",
    "smart_edgeoffload": "#00A6A6", "greedy_oracle": "#111111",
    "offline_oracle": "#555555",
}


def _plt():
    """Import Matplotlib with a headless backend suitable for CI/servers."""

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("Install matplotlib to generate plots") from exc
    return plt


def _read_csv(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _float(row: dict[str, Any], key: str, default: float = float("nan")) -> float:
    try:
        value = float(row.get(key, default))
    except (TypeError, ValueError):
        return default
    return value


def _metadata(row: dict[str, Any]) -> dict[str, Any]:
    raw = row.get("metadata", "")
    try:
        value = json.loads(raw) if raw else {}
    except (TypeError, json.JSONDecodeError):
        value = {}
    return value if isinstance(value, dict) else {}


def _finite(values: Iterable[float]) -> np.ndarray:
    data = np.asarray(list(values), dtype=float)
    return data[np.isfinite(data)]


def _strategies(rows: Sequence[dict[str, Any]]) -> list[str]:
    present = {str(row.get("strategy", "")) for row in rows}
    ordered = [name for name in STRATEGY_ORDER if name in present]
    ordered.extend(sorted(present - set(ordered) - {""}))
    return ordered


def _color(strategy: str) -> str:
    return STRATEGY_COLORS.get(strategy, "#6c757d")


def _save(fig: Any, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    import matplotlib.pyplot as plt

    plt.close(fig)
    return path


def _bucket_add(bucket: dict[str, list[float]], row: dict[str, Any]) -> None:
    for field, source in (
        ("latency", "end_to_end_ms"), ("capture", "capture_preprocess_ms"),
        ("decision", "decision_time_ms"), ("transfer", "transfer_ms"),
        ("queue", "queue_wait_ms"), ("compute", "compute_ms"),
        ("post", "post_inference_ms"), ("regret", "regret_ms"),
    ):
        value = _float(row, source)
        if math.isfinite(value):
            bucket[field].append(value)
    bucket["miss"].append(1.0 - _float(row, "deadline_met", 0.0))
    bucket["success"].append(_float(row, "success", 0.0))


def _finish_bucket(bucket: dict[str, list[float]]) -> dict[str, float]:
    def avg(name: str) -> float:
        values = bucket[name]
        return float(np.mean(values)) if values else float("nan")

    latency = bucket["latency"]
    return {
        "n": float(len(bucket["miss"])),
        "mean_latency_ms": avg("latency"),
        "p50_latency_ms": float(np.percentile(latency, 50)) if latency else float("nan"),
        "p95_latency_ms": float(np.percentile(latency, 95)) if latency else float("nan"),
        "mean_capture_preprocess_ms": avg("capture"),
        "mean_decision_time_ms": avg("decision"),
        "deadline_miss_rate": avg("miss"),
        "success_rate": avg("success"),
        "mean_transfer_ms": avg("transfer"),
        "mean_queue_wait_ms": avg("queue"),
        "mean_compute_ms": avg("compute"),
        "mean_post_inference_ms": avg("post"),
        "mean_regret_ms": avg("regret"),
    }


def _aggregate(rows: Sequence[dict[str, Any]], key_fn: Callable[[dict[str, Any]], Any]) -> dict[Any, dict[str, float]]:
    groups: dict[Any, dict[str, list[float]]] = {}
    fields = ("latency", "capture", "decision", "transfer", "queue", "compute", "post", "regret", "miss", "success")
    for row in rows:
        key = key_fn(row)
        bucket = groups.setdefault(key, {name: [] for name in fields})
        _bucket_add(bucket, row)
    return {key: _finish_bucket(bucket) for key, bucket in groups.items()}


def _ordered_values(rows: Sequence[dict[str, Any]], field: str) -> list[str]:
    values: list[str] = []
    for row in rows:
        value = str(row.get(field, ""))
        if value and value not in values:
            values.append(value)
    return values


def _plot_overview(rows: Sequence[dict[str, Any]], output: Path, plt: Any) -> list[Path]:
    strategies = _strategies(rows)
    stats = _aggregate(rows, lambda row: row.get("strategy", ""))
    metrics = (
        ("mean_latency_ms", "Mean end-to-end latency (ms)", "Latency (ms)", True),
        ("p95_latency_ms", "P95 end-to-end latency (ms)", "Latency (ms)", True),
        ("deadline_miss_rate", "Deadline miss rate", "Rate", False),
        ("mean_decision_time_ms", "Mean decision time (ms)", "Time (ms)", True),
    )
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    for ax, (field, title, ylabel, log_y) in zip(axes.flat, metrics):
        values = [stats[name].get(field, float("nan")) for name in strategies]
        bars = ax.bar(strategies, values, color=[_color(name) for name in strategies])
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=40)
        if log_y and all(value > 0 for value in values if math.isfinite(value)):
            ax.set_yscale("log")
        for bar, value in zip(bars, values):
            if math.isfinite(value):
                ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.2g}", ha="center", va="bottom", fontsize=7, rotation=90)
    return [_save(fig, output / "00_strategy_overview.png")]


def _plot_cdf(rows: Sequence[dict[str, Any]], output: Path, plt: Any) -> list[Path]:
    fig, ax = plt.subplots(figsize=(12, 6))
    for strategy in _strategies(rows):
        values = _finite(_float(row, "end_to_end_ms") for row in rows if row.get("strategy") == strategy)
        values = values[values > 0]
        if not len(values):
            continue
        values.sort()
        if len(values) > 4_000:
            values = values[np.linspace(0, len(values) - 1, 4_000, dtype=int)]
        y = np.linspace(1.0 / len(values), 1.0, len(values))
        ax.plot(values, y, label=strategy, color=_color(strategy), linewidth=1.8)
    ax.set_xscale("log")
    ax.set_xlabel("End-to-end latency (ms, log scale)")
    ax.set_ylabel("Cumulative fraction")
    ax.set_title("Latency CDF by strategy")
    ax.grid(alpha=0.25)
    ax.legend(ncol=3, fontsize=8)
    return [_save(fig, output / "01_latency_cdf.png")]


def _plot_boxplot(rows: Sequence[dict[str, Any]], output: Path, plt: Any) -> list[Path]:
    labels, data = [], []
    for strategy in _strategies(rows):
        values = _finite(_float(row, "end_to_end_ms") for row in rows if row.get("strategy") == strategy)
        values = values[values > 0]
        if len(values):
            labels.append(strategy)
            data.append(values)
    if not data:
        return []
    fig, ax = plt.subplots(figsize=(14, 7))
    try:
        plot = ax.boxplot(data, tick_labels=labels, patch_artist=True, showfliers=False)
    except TypeError:  # Matplotlib < 3.9
        plot = ax.boxplot(data, labels=labels, patch_artist=True, showfliers=False)
    for patch, label in zip(plot["boxes"], labels):
        patch.set_facecolor(_color(label))
        patch.set_alpha(0.7)
    ax.set_yscale("log")
    ax.set_ylabel("End-to-end latency (ms, log scale)")
    ax.set_title("Latency distribution by strategy")
    ax.tick_params(axis="x", rotation=40)
    ax.grid(axis="y", alpha=0.25)
    return [_save(fig, output / "02_latency_boxplot.png")]


def _plot_component_breakdown(rows: Sequence[dict[str, Any]], output: Path, plt: Any) -> list[Path]:
    strategies = _strategies(rows)
    stats = _aggregate(rows, lambda row: row.get("strategy", ""))
    components = (
        ("mean_capture_preprocess_ms", "capture/preprocess", "#8c8c8c"),
        ("mean_decision_time_ms", "decision", "#adb5bd"),
        ("mean_transfer_ms", "transfer", "#457b9d"),
        ("mean_queue_wait_ms", "queue", "#f4a261"),
        ("mean_compute_ms", "embedding inference", "#2a9d8f"),
        ("mean_post_inference_ms", "matching/database/response", "#e76f51"),
    )
    fig, ax = plt.subplots(figsize=(14, 7))
    bottom = np.zeros(len(strategies))
    for field, label, color in components:
        values = np.nan_to_num(np.asarray([stats[name].get(field, 0.0) for name in strategies]), nan=0.0, posinf=0.0, neginf=0.0)
        ax.bar(strategies, values, bottom=bottom, label=label, color=color)
        bottom += values
    ax.set_ylabel("Mean milliseconds")
    ax.set_title("Mean end-to-end latency component breakdown")
    ax.tick_params(axis="x", rotation=40)
    ax.legend()
    return [_save(fig, output / "03_component_breakdown.png")]


def _plot_action_mix(rows: Sequence[dict[str, Any]], output: Path, plt: Any, experiment: str | None = None) -> list[Path]:
    subset = [row for row in rows if experiment is None or row.get("experiment") == experiment]
    if not subset:
        return []
    strategies = _strategies(subset)
    fig, ax = plt.subplots(figsize=(14, 7))
    bottom = np.zeros(len(strategies))
    for action, color in (("local", "#6c757d"), ("edge", "#2a9d8f"), ("cloud", "#457b9d")):
        values = []
        for strategy in strategies:
            group = [row for row in subset if row.get("strategy") == strategy]
            values.append(100.0 * sum(row.get("chosen_node") == action for row in group) / max(1, len(group)))
        values = np.asarray(values)
        ax.bar(strategies, values, bottom=bottom, label=action, color=color)
        bottom += values
    title = "Action mix by strategy" if experiment is None else f"{experiment}: action mix by strategy"
    ax.set_title(title)
    ax.set_ylabel("Chosen action (%)")
    ax.set_ylim(0, 100)
    ax.tick_params(axis="x", rotation=40)
    ax.legend()
    filename = "04_action_mix.png" if experiment is None else f"{experiment.lower()}_action_mix.png"
    return [_save(fig, output / filename)]


def _plot_scenario_views(rows: Sequence[dict[str, Any]], output: Path, plt: Any, experiment: str) -> list[Path]:
    subset = [row for row in rows if row.get("experiment") == experiment]
    scenarios = _ordered_values(subset, "scenario")
    if not subset or len(scenarios) > 60:
        return []
    strategies = _strategies(subset)
    stats = _aggregate(subset, lambda row: (row.get("scenario", ""), row.get("strategy", "")))
    x = np.arange(len(scenarios))
    fig, axes = plt.subplots(2, 1, figsize=(max(13, len(scenarios) * 0.65), 12), sharex=True)
    for strategy in strategies:
        latency = [stats.get((scenario, strategy), {}).get("mean_latency_ms", np.nan) for scenario in scenarios]
        miss = [stats.get((scenario, strategy), {}).get("deadline_miss_rate", np.nan) for scenario in scenarios]
        axes[0].plot(x, latency, marker="o", label=strategy, color=_color(strategy), linewidth=1.5)
        axes[1].plot(x, miss, marker="o", label=strategy, color=_color(strategy), linewidth=1.5)
    axes[0].set_title(f"{experiment}: scenario latency comparison")
    axes[0].set_ylabel("Mean latency (ms)")
    axes[0].set_yscale("log")
    axes[1].set_title(f"{experiment}: scenario deadline violations")
    axes[1].set_ylabel("Deadline miss rate")
    axes[1].set_ylim(0, 1)
    axes[1].set_xlabel("Scenario")
    axes[1].set_xticks(x, scenarios, rotation=45, ha="right")
    axes[0].legend(ncol=4, fontsize=8, loc="upper left")
    for ax in axes:
        ax.grid(alpha=0.25)
    paths = [_save(fig, output / f"{experiment.lower()}_scenario_metrics.png")]

    matrix = np.full((len(scenarios), len(strategies)), np.nan)
    for yi, scenario in enumerate(scenarios):
        for xi, strategy in enumerate(strategies):
            matrix[yi, xi] = stats.get((scenario, strategy), {}).get("mean_latency_ms", np.nan)
    fig, ax = plt.subplots(figsize=(max(12, len(strategies)), max(5, len(scenarios) * 0.45)))
    image = ax.imshow(np.ma.masked_invalid(matrix), aspect="auto", interpolation="nearest", cmap="viridis")
    ax.set_title(f"{experiment}: mean latency heatmap")
    ax.set_xlabel("Strategy")
    ax.set_ylabel("Scenario")
    ax.set_xticks(np.arange(len(strategies)), strategies, rotation=40, ha="right")
    ax.set_yticks(np.arange(len(scenarios)), scenarios)
    fig.colorbar(image, ax=ax, label="Mean latency (ms)")
    paths.append(_save(fig, output / f"{experiment.lower()}_latency_heatmap.png"))
    return paths


def _plot_e2_load(rows: Sequence[dict[str, Any]], output: Path, plt: Any) -> list[Path]:
    subset = [row for row in rows if row.get("experiment") == "E2"]
    if not subset:
        return []
    levels = {"low": 0, "medium": 1, "high": 2}
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in subset:
        parts = str(row.get("scenario", "")).split("_")
        if len(parts) >= 3 and parts[-1] in levels:
            grouped[("_".join(parts[1:-1]), parts[-1], str(row.get("strategy", "")))].append(row)
    workloads = sorted({key[0] for key in grouped})
    strategies = _strategies(subset)
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    for ax, workload in zip(axes.flat, workloads):
        for strategy in strategies:
            values = []
            for level in ("low", "medium", "high"):
                values.append(_finish_bucket(_make_bucket(grouped.get((workload, level, strategy), []))).get("mean_latency_ms", np.nan))
            ax.plot(("low", "medium", "high"), values, marker="o", label=strategy, color=_color(strategy))
        ax.set_title(workload.replace("_", " "))
        ax.set_ylabel("Mean latency (ms)")
        ax.set_yscale("log")
        ax.grid(alpha=0.25)
    axes.flat[0].legend(ncol=3, fontsize=7)
    return [_save(fig, output / "e2_load_phase_lines.png")]


def _make_bucket(rows: Sequence[dict[str, Any]]) -> dict[str, list[float]]:
    bucket = {name: [] for name in ("latency", "capture", "decision", "transfer", "queue", "compute", "post", "regret", "miss", "success")}
    for row in rows:
        _bucket_add(bucket, row)
    return bucket


def _plot_e3_task_traces(rows: Sequence[dict[str, Any]], output: Path, plt: Any) -> list[Path]:
    subset = [row for row in rows if row.get("experiment") == "E3"]
    scenarios = _ordered_values(subset, "scenario")
    if not subset:
        return []
    strategies = _strategies(subset)
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    for ax, scenario in zip(axes.flat, scenarios):
        scenario_rows = [row for row in subset if row.get("scenario") == scenario]
        for strategy in strategies:
            ordered = [row for row in scenario_rows if row.get("strategy") == strategy]
            ordered.sort(key=lambda item: (_float(item, "arrival_ms", 0.0), str(item.get("task_id", ""))))
            values = [_float(row, "end_to_end_ms") for row in ordered]
            if values:
                ax.plot(range(len(values)), values, marker=".", linewidth=1.2, label=strategy, color=_color(strategy))
        ax.set_title(scenario)
        ax.set_xlabel("Task order")
        ax.set_ylabel("Latency (ms)")
        ax.set_yscale("log")
        ax.grid(alpha=0.25)
    for ax in list(axes.flat)[len(scenarios):]:
        ax.axis("off")
    axes.flat[0].legend(ncol=3, fontsize=7)
    return [_save(fig, output / "e3_task_latency_traces.png")]


def _plot_e4_robustness(rows: Sequence[dict[str, Any]], output: Path, plt: Any) -> list[Path]:
    subset = [row for row in rows if row.get("experiment") == "E4"]
    if not subset:
        return []
    order = ["S01_clean", "S02_stale_100ms", "S03_stale_500ms", "S04_stale_1000ms", "S05_error_5pct", "S06_error_10pct", "S07_error_20pct", "S08_missing_bandwidth", "S09_unknown_hardware", "S10_compound_anomaly"]
    scenarios = [name for name in order if name in {row.get("scenario") for row in subset}]
    strategies = _strategies(subset)
    stats = _aggregate(subset, lambda row: (row.get("scenario", ""), row.get("strategy", "")))
    x = np.arange(len(scenarios))
    fig, axes = plt.subplots(2, 1, figsize=(15, 11), sharex=True)
    for strategy in strategies:
        axes[0].plot(x, [stats.get((s, strategy), {}).get("mean_latency_ms", np.nan) for s in scenarios], marker="o", label=strategy, color=_color(strategy))
        axes[1].plot(x, [stats.get((s, strategy), {}).get("deadline_miss_rate", np.nan) for s in scenarios], marker="o", label=strategy, color=_color(strategy))
    axes[0].set_title("E4: observation robustness and latency degradation")
    axes[0].set_ylabel("Mean latency (ms)")
    axes[0].set_yscale("log")
    axes[1].set_title("E4: deadline miss under stale/noisy/missing state")
    axes[1].set_ylabel("Deadline miss rate")
    axes[1].set_ylim(0, 1)
    axes[1].set_xlabel("Observation condition")
    axes[1].set_xticks(x, scenarios, rotation=45, ha="right")
    axes[0].legend(ncol=4, fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.25)
    return [_save(fig, output / "e4_robustness.png")]


def _plot_e5_scaling(rows: Sequence[dict[str, Any]], output: Path, plt: Any) -> list[Path]:
    subset = [row for row in rows if row.get("experiment") == "E5"]
    if not subset:
        return []
    multipliers = []
    for row in subset:
        try:
            value = float(str(row.get("scenario", "")).split("_")[-1].rstrip("x"))
        except ValueError:
            continue
        if value not in multipliers:
            multipliers.append(value)
    multipliers.sort()
    if not multipliers:
        return []
    strategies = _strategies(subset)
    stats = _aggregate(subset, lambda row: (row.get("strategy", ""), row.get("scenario", "")))
    fig, axes = plt.subplots(2, 1, figsize=(14, 11), sharex=True)
    for strategy in strategies:
        latency, miss = [], []
        for multiplier in multipliers:
            values = stats.get((strategy, f"compute_{multiplier:g}x"), {})
            latency.append(values.get("mean_latency_ms", np.nan))
            miss.append(values.get("deadline_miss_rate", np.nan))
        axes[0].plot(multipliers, latency, marker="o", label=strategy, color=_color(strategy))
        axes[1].plot(multipliers, miss, marker="o", label=strategy, color=_color(strategy))
    axes[0].set_title("E5: compute-load scaling")
    axes[0].set_ylabel("Mean latency (ms)")
    axes[0].set_yscale("log")
    axes[1].set_title("E5: deadline miss under compute scaling")
    axes[1].set_ylabel("Deadline miss rate")
    axes[1].set_ylim(0, 1)
    axes[1].set_xlabel("Compute multiplier")
    axes[1].set_xscale("log")
    axes[0].legend(ncol=4, fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.25)
    return [_save(fig, output / "e5_compute_scaling.png")]


def _sweep_rows(rows: Sequence[dict[str, Any]], family: str) -> list[dict[str, Any]]:
    return [row for row in rows if row.get("sweep_family") == family]


def _plot_sweep_e1(rows: Sequence[dict[str, Any]], output: Path, plt: Any) -> list[Path]:
    subset = _sweep_rows(rows, "e1_grid")
    if not subset:
        return []
    task_types = sorted({_metadata(row).get("task_type") for row in subset})
    strategies = _strategies(subset)
    paths = []
    for task_type in task_types:
        task_rows = [row for row in subset if _metadata(row).get("task_type") == task_type]
        bandwidths = sorted({float(_metadata(row)["edge_bandwidth_mbps"]) for row in task_rows})
        rtts = sorted({float(_metadata(row)["cloud_rtt_ms"]) for row in task_rows})
        stats = _aggregate(task_rows, lambda row: (row.get("strategy", ""), float(_metadata(row).get("edge_bandwidth_mbps")), float(_metadata(row).get("cloud_rtt_ms"))))
        fig, axes = plt.subplots(3, 4, figsize=(18, 12), squeeze=False)
        for index, strategy in enumerate(strategies):
            ax = axes.flat[index]
            matrix = np.full((len(rtts), len(bandwidths)), np.nan)
            for yi, rtt in enumerate(rtts):
                for xi, bandwidth in enumerate(bandwidths):
                    matrix[yi, xi] = stats.get((strategy, bandwidth, rtt), {}).get("mean_latency_ms", np.nan)
            image = ax.imshow(matrix, aspect="auto", cmap="viridis")
            ax.set_title(strategy)
            ax.set_xticks(range(len(bandwidths)), [f"{value:g}" for value in bandwidths], rotation=40)
            ax.set_yticks(range(len(rtts)), [f"{value:g}" for value in rtts])
            ax.set_xlabel("Edge bandwidth (Mbps)")
            ax.set_ylabel("Cloud RTT (ms)")
            fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        for ax in axes.flat[len(strategies):]:
            ax.axis("off")
        fig.suptitle(f"Sweep E1 decision boundary: task type {task_type}")
        paths.append(_save(fig, output / f"sweep_e1_boundary_{task_type}.png"))
    return paths


def _plot_sweep_e2(rows: Sequence[dict[str, Any]], output: Path, plt: Any) -> list[Path]:
    subset = _sweep_rows(rows, "e2_load_phase")
    if not subset:
        return []
    strategies = _strategies(subset)
    workloads = sorted({_metadata(row).get("order", "") for row in subset})
    rates = sorted({float(_metadata(row).get("rate_per_s")) for row in subset})
    stats = _aggregate(subset, lambda row: (str(_metadata(row).get("order", "")), float(_metadata(row).get("rate_per_s")), row.get("strategy", "")))
    fig, axes = plt.subplots(2, 2, figsize=(16, 10), sharex=True)
    for ax, workload in zip(axes.flat, workloads):
        for strategy in strategies:
            ax.plot(rates, [stats.get((workload, rate, strategy), {}).get("mean_latency_ms", np.nan) for rate in rates], marker="o", label=strategy, color=_color(strategy))
        ax.set_title(workload.replace("_", " "))
        ax.set_ylabel("Mean latency (ms)")
        ax.set_yscale("log")
        ax.grid(alpha=0.25)
    axes.flat[0].legend(ncol=3, fontsize=7)
    return [_save(fig, output / "sweep_e2_load_rate.png")]


def _plot_sweep_e3(rows: Sequence[dict[str, Any]], output: Path, plt: Any) -> list[Path]:
    subset = _sweep_rows(rows, "e3_trace")
    if not subset:
        return []
    strategies = _strategies(subset)
    modes = sorted({_metadata(row).get("trace_mode", "") for row in subset})
    rates = sorted({float(_metadata(row).get("rate_per_s")) for row in subset})
    stats = _aggregate(subset, lambda row: (str(_metadata(row).get("trace_mode", "")), float(_metadata(row).get("rate_per_s")), row.get("strategy", "")))
    fig, axes = plt.subplots(2, 2, figsize=(16, 10), sharex=True)
    for ax, mode in zip(axes.flat, modes):
        for strategy in strategies:
            ax.plot(rates, [stats.get((mode, rate, strategy), {}).get("mean_latency_ms", np.nan) for rate in rates], marker="o", label=strategy, color=_color(strategy))
        ax.set_title(mode.replace("_", " "))
        ax.set_ylabel("Mean latency (ms)")
        ax.set_yscale("log")
        ax.grid(alpha=0.25)
    axes.flat[0].legend(ncol=3, fontsize=7)
    return [_save(fig, output / "sweep_e3_trace_rate.png")]


def _plot_sweep_e4(rows: Sequence[dict[str, Any]], output: Path, plt: Any) -> list[Path]:
    subset = _sweep_rows(rows, "e4_observation")
    if not subset:
        return []
    strategies = _strategies(subset)
    ages = sorted({float(_metadata(row).get("state_age_ms")) for row in subset})
    errors = sorted({float(_metadata(row).get("relative_error")) for row in subset})
    subset = [row for row in subset if _metadata(row).get("missing") == "none"]
    stats = _aggregate(subset, lambda row: (row.get("strategy", ""), float(_metadata(row).get("state_age_ms")), float(_metadata(row).get("relative_error"))))
    fig, axes = plt.subplots(3, 4, figsize=(18, 12), squeeze=False)
    for index, strategy in enumerate(strategies):
        ax = axes.flat[index]
        matrix = np.full((len(ages), len(errors)), np.nan)
        for yi, age in enumerate(ages):
            for xi, error in enumerate(errors):
                matrix[yi, xi] = stats.get((strategy, age, error), {}).get("mean_latency_ms", np.nan)
        image = ax.imshow(matrix, aspect="auto", cmap="magma")
        ax.set_title(strategy)
        ax.set_xticks(range(len(errors)), [f"{value:.0%}" for value in errors], rotation=40)
        ax.set_yticks(range(len(ages)), [f"{value:g}" for value in ages])
        ax.set_xlabel("Relative state error")
        ax.set_ylabel("State age (ms)")
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    for ax in axes.flat[len(strategies):]:
        ax.axis("off")
    fig.suptitle("Sweep E4 robustness: latency with no missing fields")
    return [_save(fig, output / "sweep_e4_observation_heatmap.png")]


def _plot_sweep_e5(rows: Sequence[dict[str, Any]], output: Path, plt: Any) -> list[Path]:
    subset = _sweep_rows(rows, "e5_api_break_even")
    if not subset:
        return []
    multipliers = sorted({float(_metadata(row).get("compute_multiplier")) for row in subset})
    api_latencies = sorted({float(_metadata(row).get("api_latency_ms")) for row in subset})
    subset = [row for row in subset if float(_metadata(row).get("input_multiplier")) == 1.0]
    stats = _aggregate(subset, lambda row: (row.get("strategy", ""), float(_metadata(row).get("compute_multiplier")), float(_metadata(row).get("api_latency_ms"))))
    matrix = np.full((len(multipliers), len(api_latencies)), np.nan)
    miss_matrix = np.full_like(matrix, np.nan)
    for yi, multiplier in enumerate(multipliers):
        for xi, api_latency in enumerate(api_latencies):
            api = stats.get(("api", multiplier, api_latency), {})
            state = stats.get(("state", multiplier, api_latency), {})
            if api and state:
                matrix[yi, xi] = api.get("mean_latency_ms", np.nan) - state.get("mean_latency_ms", np.nan)
                miss_matrix[yi, xi] = api.get("deadline_miss_rate", np.nan) - state.get("deadline_miss_rate", np.nan)
    paths = []
    for values, title, filename, label in (
        (matrix, "API minus State mean latency", "sweep_e5_api_break_even_latency.png", "Latency difference (ms)"),
        (miss_matrix, "API minus State deadline miss rate", "sweep_e5_api_break_even_miss.png", "Miss-rate difference"),
    ):
        fig, ax = plt.subplots(figsize=(12, 7))
        image = ax.imshow(values, aspect="auto", cmap="coolwarm")
        ax.set_title(f"Sweep E5 break-even: {title} (input multiplier=1.0)")
        ax.set_xlabel("API decision latency (ms)")
        ax.set_ylabel("Compute multiplier")
        ax.set_xticks(range(len(api_latencies)), [f"{value:g}" for value in api_latencies])
        ax.set_yticks(range(len(multipliers)), [f"{value:g}x" for value in multipliers])
        fig.colorbar(image, ax=ax, label=label)
        paths.append(_save(fig, output / filename))
    return paths


def _plot_sweep_boundary(rows: Sequence[dict[str, Any]], output: Path, plt: Any) -> list[Path]:
    subset = _sweep_rows(rows, "boundary_random")
    if not subset:
        return []
    strategies = [name for name in _strategies(subset) if name not in {"greedy_oracle", "offline_oracle"}]
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    for strategy in strategies:
        data = [row for row in subset if row.get("strategy") == strategy]
        axes[0].scatter([_metadata(row).get("edge_bandwidth_mbps", np.nan) for row in data], [_metadata(row).get("edge_rtt_ms", np.nan) for row in data], label=strategy, color=_color(strategy), alpha=0.65)
        axes[1].scatter([_metadata(row).get("compute_multiplier", np.nan) for row in data], [_float(row, "end_to_end_ms") for row in data], label=strategy, color=_color(strategy), alpha=0.65)
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Edge bandwidth (Mbps)")
    axes[0].set_ylabel("Edge RTT (ms)")
    axes[0].set_title("Random boundary samples: network regime")
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Compute multiplier")
    axes[1].set_ylabel("End-to-end latency (ms)")
    axes[1].set_title("Random boundary samples: compute regime")
    axes[0].legend(ncol=3, fontsize=7)
    for ax in axes:
        ax.grid(alpha=0.25)
    return [_save(fig, output / "sweep_boundary_random_scatter.png")]


def plot_summary(summary_csv: str | Path, output_dir: str | Path) -> list[Path]:
    """Backward-compatible summary-only plotting entry point."""

    rows = _read_csv(summary_csv)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    plt = _plt()
    strategies = [row.get("strategy", "") for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, field, title, ylabel in (
        (axes[0], "mean_latency_ms", "Mean latency (ms)", "ms"),
        (axes[1], "deadline_miss_rate", "Deadline miss rate", "Rate"),
    ):
        values = [_float(row, field) for row in rows]
        ax.bar(strategies, values, color=[_color(name) for name in strategies])
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=40)
    return [_save(fig, output / "summary_bar.png")]


def plot_experiment_suite(task_csv: str | Path, output_dir: str | Path, summary_csv: str | Path | None = None) -> list[Path]:
    """Generate every applicable chart for one task-level result CSV."""

    rows = _read_csv(task_csv)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"No task-level rows found in {task_csv}")
    plt = _plt()
    paths: list[Path] = []
    purposes: dict[str, str] = {}

    def add(generated: Sequence[Path], purpose: str) -> None:
        for path in generated:
            paths.append(path)
            purposes[path.name] = purpose

    add(_plot_overview(rows, output, plt), "Strategy overview: latency, tail latency, deadline misses and decision overhead.")
    add(_plot_cdf(rows, output, plt), "Cumulative latency distribution across task-level observations.")
    add(_plot_boxplot(rows, output, plt), "Latency distribution by strategy.")
    add(_plot_component_breakdown(rows, output, plt), "Mean decision, transfer, queue and compute components.")
    add(_plot_action_mix(rows, output, plt), "Percentage of tasks assigned to local, edge and cloud.")
    for experiment in _ordered_values(rows, "experiment"):
        add(_plot_action_mix(rows, output, plt, experiment), f"{experiment} action allocation mix.")
        add(_plot_scenario_views(rows, output, plt, experiment), f"{experiment} scenario latency, deadline and heatmap views.")
    add(_plot_e2_load(rows, output, plt), "E2 load-phase lines across workload order and arrival-rate levels.")
    add(_plot_e3_task_traces(rows, output, plt), "E3 task-order latency traces for time-varying profiles.")
    add(_plot_e4_robustness(rows, output, plt), "E4 stale, noisy and missing-observation robustness.")
    add(_plot_e5_scaling(rows, output, plt), "E5 compute-scaling latency and deadline curves.")
    add(_plot_sweep_e1(rows, output, plt), "Exploratory E1 bandwidth/RTT decision-boundary heatmaps.")
    add(_plot_sweep_e2(rows, output, plt), "Exploratory E2 arrival-rate/load-phase curves.")
    add(_plot_sweep_e3(rows, output, plt), "Exploratory E3 trace-mode/rate curves.")
    add(_plot_sweep_e4(rows, output, plt), "Exploratory E4 observation-age/error heatmaps.")
    add(_plot_sweep_e5(rows, output, plt), "Exploratory E5 API-vs-State break-even heatmaps.")
    add(_plot_sweep_boundary(rows, output, plt), "Exploratory random multi-factor boundary scatter plots.")

    manifest = {
        "input": str(Path(task_csv)),
        "summary_input": str(Path(summary_csv)) if summary_csv else None,
        "row_count": len(rows),
        "strategy_count": len(_strategies(rows)),
        "strategies": _strategies(rows),
        "figure_count": len(paths),
        "figures": [{"file": path.name, "purpose": purposes.get(path.name, "")} for path in paths],
        "note": "Plots are descriptive summaries. Formal claims require frozen seeds and statistical protocol.",
    }
    (output / "plot_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (output / "README.md").write_text(
        "# Generated experiment plots\n\n"
        f"Input rows: {len(rows)}\n\n"
        "Each PNG is registered in `plot_manifest.json` with its intended interpretation.\n"
        "Use the task-level CSV as the source of truth; charts are derived artifacts.\n",
        encoding="utf-8",
    )
    return paths
