"""Classified, reader-oriented plots for the formal E1-E5 suite.

The old plot pack treated every scenario as if it were an ordered time axis.
This module makes the chart semantics explicit:

* E1 is a set of unordered conflict snapshots -> heatmap.
* E2 is a categorical workload x rate matrix -> matrix heatmap.
* E3 contains actual temporal traces -> time-series lines plus a summary heatmap.
* E4 separates numeric sensitivity sweeps from categorical failures.
* E5 is an ordered compute multiplier sweep -> scaling lines.

All strategies remain present in the summary/matrix figures.  Time-series
figures use a small, documented focus set so that the temporal signal remains
readable rather than becoming eight overlapping lines.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from edgecloud.plotting import STRATEGY_COLORS, _color
from .plot import _close, _meta, _rows, _strategies, _value, plot_training_history


def _mean(rows: Iterable[dict[str, Any]], field: str) -> float:
    values = np.asarray([_value(row, field) for row in rows], dtype=float)
    values = values[np.isfinite(values)]
    return float(np.mean(values)) if len(values) else float("nan")


def _p95(rows: Iterable[dict[str, Any]], field: str = "end_to_end_ms") -> float:
    values = np.asarray([_value(row, field) for row in rows], dtype=float)
    values = values[np.isfinite(values)]
    return float(np.percentile(values, 95)) if len(values) else float("nan")


def _miss(rows: Iterable[dict[str, Any]]) -> float:
    values = np.asarray([1.0 - _value(row, "deadline_met") for row in rows], dtype=float)
    return float(np.mean(values)) if len(values) else float("nan")


def _matrix(rows: list[dict[str, Any]], scenarios: list[str], strategies: list[str], field: str) -> np.ndarray:
    result = np.full((len(scenarios), len(strategies)), np.nan)
    for yi, scenario in enumerate(scenarios):
        for xi, strategy in enumerate(strategies):
            group = [row for row in rows if row.get("scenario") == scenario and row.get("strategy") == strategy]
            result[yi, xi] = _mean(group, field)
    return result


def _heatmap(plt: Any, matrix: np.ndarray, rows: list[str], columns: list[str], title: str, path: Path, *, percent: bool = False) -> Path:
    from matplotlib.colors import LogNorm

    fig, ax = plt.subplots(figsize=(max(12, len(columns) * 1.25), max(5, len(rows) * 0.46)))
    finite = matrix[np.isfinite(matrix) & (matrix > 0)]
    if len(finite) and not percent:
        image = ax.imshow(matrix, aspect="auto", interpolation="nearest", cmap="YlOrRd", norm=LogNorm(vmin=max(float(np.min(finite)), 1e-3), vmax=float(np.max(finite))))
    else:
        image = ax.imshow(matrix, aspect="auto", interpolation="nearest", cmap="YlOrRd", vmin=0.0, vmax=1.0 if percent else None)
    ax.set_title(title)
    ax.set_xticks(np.arange(len(columns)), [name.upper() for name in columns], rotation=35, ha="right")
    ax.set_yticks(np.arange(len(rows)), rows)
    ax.set_xlabel("Strategy")
    ax.set_ylabel("Scenario")
    for yi in range(matrix.shape[0]):
        for xi in range(matrix.shape[1]):
            value = matrix[yi, xi]
            if np.isfinite(value):
                label = f"{value * 100:.1f}%" if percent else f"{value:.0f}"
                ax.text(xi, yi, label, ha="center", va="center", fontsize=7, color="black")
    fig.colorbar(image, ax=ax, label="Rate (%)" if percent else "Mean latency (ms)")
    return _close(fig, path)


def _scenario_order(rows: list[dict[str, Any]], experiment: str, *, key: str = "scenario_order") -> list[str]:
    groups: dict[str, dict[str, Any]] = {}
    for row in rows:
        if row.get("experiment") != experiment:
            continue
        scenario = str(row.get("scenario", ""))
        meta = _meta(row)
        groups.setdefault(scenario, meta)
    return [name for name, _ in sorted(groups.items(), key=lambda item: (item[1].get(key, 0), item[0]))]


def _plot_summary(rows: list[dict[str, Any]], output: Path, plt: Any, strategies: list[str]) -> list[Path]:
    stats: dict[str, dict[str, float]] = {}
    for strategy in strategies:
        group = [row for row in rows if row.get("strategy") == strategy]
        stats[strategy] = {"mean": _mean(group, "end_to_end_ms"), "p95": _p95(group), "miss": _miss(group)}
    paths: list[Path] = []
    fig, axes = plt.subplots(1, 3, figsize=(18, 7), gridspec_kw={"width_ratios": (1.25, 1.25, 1.0)})
    for axis, field, title, percent in (
        (axes[0], "mean", "Mean latency", False),
        (axes[1], "p95", "P95 latency", False),
        (axes[2], "miss", "Deadline miss", True),
    ):
        ordered = sorted(strategies, key=lambda name: stats[name][field], reverse=True)
        values = np.asarray([stats[name][field] * (100.0 if percent else 1.0) for name in ordered], dtype=float)
        y = np.arange(len(ordered))
        bars = axis.barh(y, values, color=[_color(name) for name in ordered])
        axis.set_yticks(y, [name.upper() for name in ordered])
        axis.invert_yaxis()
        axis.set_title(title)
        axis.set_xlabel("Percent" if percent else "Milliseconds")
        axis.grid(axis="x", alpha=0.25)
        for bar, value in zip(bars, values):
            axis.text(bar.get_width() + max(values) * 0.015, bar.get_y() + bar.get_height() / 2, f"{value:.1f}{'%' if percent else ''}", va="center", fontsize=8)
    fig.suptitle("E1-E5 strategy summary — ranked bars, not scenario lines", fontsize=14)
    paths.append(_close(fig, output / "v6_strategy_summary.png"))

    fig, ax = plt.subplots(figsize=(10, 7))
    for strategy in strategies:
        point = stats[strategy]
        ax.scatter(point["miss"] * 100.0, point["mean"], s=140, color=_color(strategy), edgecolor="black", linewidth=0.4)
        ax.annotate(strategy.upper(), (point["miss"] * 100.0, point["mean"]), xytext=(6, 5), textcoords="offset points", fontsize=9)
    ax.set_xlabel("Deadline miss rate (%) — lower is better")
    ax.set_ylabel("Mean end-to-end latency (ms) — lower is better")
    ax.set_title("Performance trade-off: lower-left is better")
    ax.grid(alpha=0.25)
    paths.append(_close(fig, output / "v6_strategy_tradeoff.png"))
    return paths


def _plot_e1(rows: list[dict[str, Any]], output: Path, plt: Any, strategies: list[str]) -> list[Path]:
    subset = [row for row in rows if row.get("experiment") == "E1"]
    scenarios = _scenario_order(rows, "E1")
    return [_heatmap(plt, _matrix(subset, scenarios, strategies, "end_to_end_ms"), scenarios, strategies, "E1 conflict snapshots — unordered scenario heatmap", output / "v6_e1_snapshot_heatmap.png")]


def _plot_e2(rows: list[dict[str, Any]], output: Path, plt: Any, strategies: list[str]) -> list[Path]:
    subset = [row for row in rows if row.get("experiment") == "E2"]
    metas: dict[str, dict[str, Any]] = {}
    for row in subset:
        metas.setdefault(str(row.get("scenario", "")), _meta(row))
    scenarios = [name for name, _ in sorted(metas.items(), key=lambda item: (item[1].get("order_label", ""), item[1].get("rate_order", 0), item[0]))]
    latency = _matrix(subset, scenarios, strategies, "end_to_end_ms")
    miss = _matrix(subset, scenarios, strategies, "deadline_met")
    miss = 1.0 - miss
    fig, axes = plt.subplots(1, 2, figsize=(19, max(6, len(scenarios) * 0.48)), gridspec_kw={"width_ratios": (1.25, 1.0)})
    for axis, matrix, title, percent in (
        (axes[0], latency, "E2 workload × rate matrix — mean latency", False),
        (axes[1], miss, "E2 workload × rate matrix — deadline miss", True),
    ):
        finite = matrix[np.isfinite(matrix) & (matrix > 0)]
        from matplotlib.colors import LogNorm
        if percent:
            image = axis.imshow(matrix, aspect="auto", interpolation="nearest", cmap="YlOrRd", vmin=0.0, vmax=1.0)
        else:
            image = axis.imshow(matrix, aspect="auto", interpolation="nearest", cmap="YlOrRd", norm=LogNorm(vmin=max(float(np.min(finite)), 1e-3), vmax=float(np.max(finite))))
        axis.set_title(title)
        axis.set_xticks(np.arange(len(strategies)), [name.upper() for name in strategies], rotation=35, ha="right")
        axis.set_yticks(np.arange(len(scenarios)), scenarios)
        for yi in range(matrix.shape[0]):
            for xi in range(matrix.shape[1]):
                value = matrix[yi, xi]
                if np.isfinite(value):
                    axis.text(xi, yi, f"{value * 100:.0f}%" if percent else f"{value:.0f}", ha="center", va="center", fontsize=6)
        fig.colorbar(image, ax=axis, label="Rate" if percent else "Mean latency (ms)")
    fig.suptitle("E2 is a categorical matrix, so no line connects unrelated workload types", fontsize=14)
    return [_close(fig, output / "v6_e2_load_matrix.png")]


def _bin_trace(rows: list[dict[str, Any]], strategy: str, bins: int = 12) -> tuple[np.ndarray, np.ndarray]:
    values = [(float(_value(row, "arrival_ms")), float(_value(row, "end_to_end_ms"))) for row in rows if np.isfinite(_value(row, "arrival_ms")) and np.isfinite(_value(row, "end_to_end_ms"))]
    if not values:
        return np.asarray([]), np.asarray([])
    values.sort()
    chunks = np.array_split(np.asarray(values, dtype=float), min(bins, len(values)))
    x = np.asarray([float(np.mean(chunk[:, 0])) for chunk in chunks])
    y = np.asarray([float(np.median(chunk[:, 1])) for chunk in chunks])
    return x, y


def _plot_e3(rows: list[dict[str, Any]], output: Path, plt: Any, strategies: list[str]) -> list[Path]:
    subset = [row for row in rows if row.get("experiment") == "E3"]
    scenarios = _scenario_order(rows, "E3", key="trace_order")
    paths = [_heatmap(plt, _matrix(subset, scenarios, strategies, "end_to_end_ms"), scenarios, strategies, "E3 trace summary — scenario heatmap", output / "v6_e3_trace_summary.png")]
    focus = [name for name in ("cloud", "state", "ddqn", "smart_edgeoffload") if name in strategies]
    fig, axes = plt.subplots(2, 4, figsize=(18, 9), sharey=False)
    for axis, scenario in zip(axes.flat, scenarios):
        for strategy in focus:
            group = [row for row in subset if row.get("scenario") == scenario and row.get("strategy") == strategy]
            x, y = _bin_trace(group, strategy)
            if len(x):
                axis.plot(x, y, marker="o", linewidth=1.8, label=strategy.upper(), color=_color(strategy))
        axis.set_title(scenario.replace("_", " "))
        axis.set_xlabel("Arrival time (ms)")
        axis.set_ylabel("Median latency (ms)")
        axis.grid(alpha=0.25)
    for axis in list(axes.flat)[len(scenarios):]:
        axis.axis("off")
    axes.flat[0].legend(ncol=2, fontsize=8)
    fig.suptitle("E3 ordered time traces — focused policies only; summary heatmap contains all strategies", fontsize=14)
    paths.append(_close(fig, output / "v6_e3_time_traces.png"))
    return paths


def _plot_e4(rows: list[dict[str, Any]], output: Path, plt: Any, strategies: list[str]) -> list[Path]:
    subset = [row for row in rows if row.get("experiment") == "E4"]
    meta_by_scenario: dict[str, dict[str, Any]] = {}
    for row in subset:
        meta_by_scenario.setdefault(str(row.get("scenario", "")), _meta(row))
    paths: list[Path] = []
    # Numeric sensitivity is meant to show response to a continuous change,
    # not to repeat the complete strategy leaderboard. The full comparison
    # remains available in the summary and categorical heatmaps below.
    line_strategies = [
        name for name in ("cloud", "state", "dqn", "ddqn", "smart_edgeoffload")
        if name in strategies
    ]
    fig, axes = plt.subplots(1, 2, figsize=(17, 6))
    for axis, group_name, field, xlabel in (
        (axes[0], "stale", "axis_value", "State age (ms)"),
        (axes[1], "error", "axis_value", "Measurement error (%)"),
    ):
        scenarios = [name for name, meta in meta_by_scenario.items() if meta.get("robustness_group") == group_name]
        scenarios.sort(key=lambda name: float(meta_by_scenario[name].get(field, 0.0)))
        for strategy in line_strategies:
            values = []
            for scenario in scenarios:
                group = [row for row in subset if row.get("scenario") == scenario and row.get("strategy") == strategy]
                values.append(_mean(group, "end_to_end_ms"))
            axis.plot([float(meta_by_scenario[name][field]) for name in scenarios], values, marker="o", linewidth=1.5, label=strategy.upper(), color=_color(strategy))
        axis.set_title(f"E4 {group_name} sensitivity")
        axis.set_xlabel(xlabel)
        axis.set_ylabel("Mean latency (ms)")
        axis.grid(alpha=0.25)
    axes[0].legend(ncol=2, fontsize=8, title="Focused policies")
    fig.suptitle("E4 numeric sensitivity — focused policies; full comparison is in anomaly heatmaps", fontsize=14)
    paths.append(_close(fig, output / "v6_e4_numeric_sensitivity.png"))

    scenarios = [name for name, meta in meta_by_scenario.items() if meta.get("robustness_group") == "categorical"]
    scenarios.sort(key=lambda name: str(meta_by_scenario[name].get("axis_value", "")))
    fig, axes = plt.subplots(1, 2, figsize=(18, max(5, len(scenarios) * 0.5)), gridspec_kw={"width_ratios": (1.25, 1.0)})
    for axis, field, title, percent in (
        (axes[0], "end_to_end_ms", "E4 categorical anomalies — latency", False),
        (axes[1], "deadline_met", "E4 categorical anomalies — deadline miss", True),
    ):
        matrix = _matrix(subset, scenarios, strategies, field)
        if percent:
            matrix = 1.0 - matrix
        finite = matrix[np.isfinite(matrix) & (matrix > 0)]
        from matplotlib.colors import LogNorm
        image = axes[0].imshow(matrix, aspect="auto", interpolation="nearest", cmap="YlOrRd", norm=LogNorm(vmin=max(float(np.min(finite)), 1e-3), vmax=float(np.max(finite)))) if not percent else axis.imshow(matrix, aspect="auto", interpolation="nearest", cmap="YlOrRd", vmin=0.0, vmax=1.0)
        axis.set_title(title)
        axis.set_xticks(np.arange(len(strategies)), [name.upper() for name in strategies], rotation=35, ha="right")
        axis.set_yticks(np.arange(len(scenarios)), [str(meta_by_scenario[name].get("axis_value", name)) for name in scenarios])
        for yi in range(matrix.shape[0]):
            for xi in range(matrix.shape[1]):
                value = matrix[yi, xi]
                if np.isfinite(value):
                    axis.text(xi, yi, f"{value * 100:.0f}%" if percent else f"{value:.0f}", ha="center", va="center", fontsize=6)
        fig.colorbar(image, ax=axis, label="Rate" if percent else "Mean latency (ms)")
    paths.append(_close(fig, output / "v6_e4_categorical_anomalies.png"))
    return paths


def _plot_e5(rows: list[dict[str, Any]], output: Path, plt: Any, strategies: list[str]) -> list[Path]:
    subset = [row for row in rows if row.get("experiment") == "E5"]
    meta_by_scenario: dict[str, dict[str, Any]] = {}
    for row in subset:
        meta_by_scenario.setdefault(str(row.get("scenario", "")), _meta(row))
    # The formal E5 is a held-out generalization matrix (train-like, unseen
    # rate/order, burst, stale state and capacity/network shifts).  It is not
    # an ordered numeric sweep, so never connect these cases with a line.
    if not any("axis_value" in meta for meta in meta_by_scenario.values()):
        scenarios = [name for name, _ in sorted(meta_by_scenario.items(), key=lambda item: (item[1].get("scenario_order", 0), item[0]))]
        latency = _matrix(subset, scenarios, strategies, "end_to_end_ms")
        miss = 1.0 - _matrix(subset, scenarios, strategies, "deadline_met")
        fig, axes = plt.subplots(1, 2, figsize=(19, max(5, len(scenarios) * 0.5)), gridspec_kw={"width_ratios": (1.25, 1.0)})
        for axis, matrix, title, percent in (
            (axes[0], latency, "E5 held-out cases — mean latency", False),
            (axes[1], miss, "E5 held-out cases — deadline miss", True),
        ):
            from matplotlib.colors import LogNorm
            finite = matrix[np.isfinite(matrix) & (matrix > 0)]
            image = axis.imshow(matrix, aspect="auto", interpolation="nearest", cmap="YlOrRd", vmin=0.0, vmax=1.0) if percent else axis.imshow(matrix, aspect="auto", interpolation="nearest", cmap="YlOrRd", norm=LogNorm(vmin=max(float(np.min(finite)), 1e-3), vmax=float(np.max(finite))))
            axis.set_title(title)
            axis.set_xticks(np.arange(len(strategies)), [name.upper() for name in strategies], rotation=35, ha="right")
            axis.set_yticks(np.arange(len(scenarios)), scenarios)
            for yi in range(matrix.shape[0]):
                for xi in range(matrix.shape[1]):
                    value = matrix[yi, xi]
                    if np.isfinite(value):
                        axis.text(xi, yi, f"{value * 100:.0f}%" if percent else f"{value:.0f}", ha="center", va="center", fontsize=6)
            fig.colorbar(image, ax=axis, label="Rate" if percent else "Mean latency (ms)")
        fig.suptitle("E5 is a categorical generalization matrix, not a time series", fontsize=14)
        return [_close(fig, output / "v6_e5_generalization_matrix.png")]

    scenarios = sorted(meta_by_scenario, key=lambda name: float(meta_by_scenario[name].get("axis_value", 0.0)))
    x = np.asarray([float(meta_by_scenario[name]["axis_value"]) for name in scenarios])
    fig, axes = plt.subplots(1, 2, figsize=(17, 6))
    for strategy in strategies:
        means = []
        misses = []
        for scenario in scenarios:
            group = [row for row in subset if row.get("scenario") == scenario and row.get("strategy") == strategy]
            means.append(_mean(group, "end_to_end_ms"))
            misses.append(_miss(group))
        axes[0].plot(x, means, marker="o", linewidth=1.7, label=strategy.upper(), color=_color(strategy))
        axes[1].plot(x, misses, marker="o", linewidth=1.7, label=strategy.upper(), color=_color(strategy))
    axes[0].set_title("E5 ordered compute scaling — latency")
    axes[0].set_ylabel("Mean latency (ms)")
    axes[1].set_title("E5 ordered compute scaling — deadline miss")
    axes[1].set_ylabel("Deadline miss rate")
    axes[1].set_ylim(0, 1)
    for axis in axes:
        axis.set_xlabel("Compute multiplier (ordered)")
        axis.grid(alpha=0.25)
    axes[0].legend(ncol=2, fontsize=8)
    return [_close(fig, output / "v6_e5_scaling_curve.png")]


def _plot_auth(rows: list[dict[str, Any]], output: Path, plt: Any, strategies: list[str]) -> list[Path]:
    face = [row for row in rows if row.get("application") == "face" and row.get("operation") == "login"]
    if not face:
        return []
    matrix = np.zeros((3, len(strategies)))
    for xi, strategy in enumerate(strategies):
        group = [row for row in face if row.get("strategy") == strategy]
        genuine = np.asarray([_value(row, "is_genuine") for row in group], dtype=float)
        accepted = np.asarray([_value(row, "authentication_accepted") for row in group], dtype=float)
        success = np.asarray([_value(row, "authentication_success") for row in group], dtype=float)
        matrix[0, xi] = np.mean(accepted[genuine == 0]) if np.any(genuine == 0) else 0.0
        matrix[1, xi] = 1.0 - np.mean(accepted[genuine == 1]) if np.any(genuine == 1) else 0.0
        matrix[2, xi] = 1.0 - np.mean(success) if len(success) else 0.0
    fig, ax = plt.subplots(figsize=(14, 4.8))
    image = ax.imshow(matrix, aspect="auto", interpolation="nearest", cmap="YlOrRd", vmin=0.0, vmax=max(0.01, float(np.max(matrix))))
    ax.set_title("Face authentication metrics — security errors separated from system failures")
    ax.set_yticks(np.arange(3), ["FAR", "FNMR", "System/auth failure"])
    ax.set_xticks(np.arange(len(strategies)), [name.upper() for name in strategies], rotation=35, ha="right")
    for yi in range(3):
        for xi in range(len(strategies)):
            ax.text(xi, yi, f"{matrix[yi, xi] * 100:.2f}%", ha="center", va="center", fontsize=8)
    fig.colorbar(image, ax=ax, label="Rate")
    return [_close(fig, output / "v6_face_authentication_heatmap.png")]


def plot_classified_suite(task_csv: str | Path, output_dir: str | Path, history_json: str | Path | None = None) -> list[Path]:
    """Generate the compact classified chart pack used by the formal runner."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = _rows(task_csv)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    strategies = _strategies(rows)
    paths: list[Path] = []
    paths.extend(_plot_summary(rows, output, plt, strategies))
    paths.extend(_plot_e1(rows, output, plt, strategies))
    paths.extend(_plot_e2(rows, output, plt, strategies))
    paths.extend(_plot_e3(rows, output, plt, strategies))
    paths.extend(_plot_e4(rows, output, plt, strategies))
    paths.extend(_plot_e5(rows, output, plt, strategies))
    paths.extend(_plot_auth(rows, output, plt, strategies))
    if history_json:
        paths.extend(plot_training_history(history_json, output))
    manifest = {
        "input": str(Path(task_csv)),
        "figure_count": len(paths),
        "figures": [path.name for path in paths],
        "semantics": {
            "E1": "unordered conflict snapshots -> heatmap",
            "E2": "categorical workload x rate -> matrix heatmap",
            "E3": "ordered time traces -> focused time-series lines plus all-strategy heatmap",
            "E4": "numeric freshness/error sensitivity -> lines; anomaly/failure modes -> heatmap",
            "E5": "formal held-out generalization cases -> matrix heatmap; ordered scaling lines are reserved for the compatibility compute-scaling workload",
        },
        "strategy_colors": {name: STRATEGY_COLORS.get(name, _color(name)) for name in strategies},
    }
    (output / "classified_plot_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return paths

