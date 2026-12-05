"""Two-layer presentation plots: full baseline plus focused core comparisons.

All strategies are still evaluated in the CSV.  This module only changes the
presentation layer so the main report can focus on Smart EdgeOffload, Rule,
State and DDQN without hiding the complete evidence.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .redesigned_plots import (
    STRATEGY_LABELS,
    STRATEGIES,
    _close,
    _color,
    _mean,
    _meta,
    _number,
    _read_rows,
    _setup_matplotlib,
    _percentile,
)


FOCUS_STRATEGIES = ("rule", "state", "ddqn", "smart_edgeoffload")


def _phase_grid(
    rows: list[dict[str, Any]],
    grid_name: str,
    metric: str,
    strategies: tuple[str, ...] = FOCUS_STRATEGIES,
) -> tuple[list[float], list[float], np.ndarray, np.ndarray]:
    subset = [row for row in rows if row.get("experiment") == "E2" and _meta(row).get("grid_name") == grid_name]
    metas = [_meta(row) for row in subset]
    x_values = sorted({float(meta.get("x_value")) for meta in metas}, key=lambda value: next(meta.get("x_order", 0) for meta in metas if float(meta.get("x_value")) == value))
    y_values = sorted({float(meta.get("y_value")) for meta in metas}, key=lambda value: next(meta.get("y_order", 0) for meta in metas if float(meta.get("y_value")) == value))
    winner = np.full((len(y_values), len(x_values)), -1, dtype=int)
    value_matrix = np.full((len(y_values), len(x_values)), np.nan, dtype=float)
    for yi, y_value in enumerate(y_values):
        for xi, x_value in enumerate(x_values):
            cell = [
                row for row in subset
                if float(_meta(row).get("x_value")) == x_value and float(_meta(row).get("y_value")) == y_value
            ]
            scores: dict[str, float] = {}
            for strategy in strategies:
                group = [row for row in cell if row.get("strategy") == strategy]
                if metric == "latency":
                    scores[strategy] = _mean(group, "end_to_end_ms")
                else:
                    scores[strategy] = 100.0 * (1.0 - _mean(group, "deadline_met"))
            finite = {name: value for name, value in scores.items() if np.isfinite(value)}
            if finite:
                selected = min(finite, key=finite.get)
                winner[yi, xi] = strategies.index(selected)
                value_matrix[yi, xi] = finite[selected]
    return x_values, y_values, winner, value_matrix


def _draw_winner_map(axis: Any, winner: np.ndarray, values: np.ndarray, x_values: list[float], y_values: list[float], strategies: tuple[str, ...], title: str, x_label: str, y_label: str, labels: list[str] | None = None) -> None:
    import matplotlib.colors as mcolors

    cmap = mcolors.ListedColormap([_color(name) for name in strategies])
    masked = np.ma.masked_where(winner < 0, winner)
    axis.imshow(masked, cmap=cmap, vmin=0, vmax=len(strategies) - 1, aspect="auto", interpolation="nearest")
    axis.set_xticks(range(len(x_values)), labels or [f"{value:g}" for value in x_values], rotation=25, ha="right")
    axis.set_yticks(range(len(y_values)), [f"{value:g}" for value in y_values])
    axis.set_xlabel(x_label)
    axis.set_ylabel(y_label)
    axis.set_title(title)
    for yi in range(winner.shape[0]):
        for xi in range(winner.shape[1]):
            index = int(winner[yi, xi])
            if index >= 0 and np.isfinite(values[yi, xi]):
                unit = "%" if "違約" in title else "毫秒"
                axis.text(xi, yi, f"{STRATEGY_LABELS[strategies[index]]}\n{values[yi, xi]:.0f}{unit}", ha="center", va="center", fontsize=7)
    axis.grid(which="major", color="white", linewidth=1.6)
    axis.set_axisbelow(False)


def _plot_baseline(rows: list[dict[str, Any]], output: Path, plt: Any) -> list[Path]:
    subset = [row for row in rows if row.get("experiment") == "E1"]
    data = {}
    for strategy in STRATEGIES:
        group = [row for row in subset if row.get("strategy") == strategy]
        if group:
            data[strategy] = {
                "mean": _mean(group, "end_to_end_ms"),
                "p95": _percentile(group, "end_to_end_ms", 95),
                "miss": 100.0 * (1.0 - _mean(group, "deadline_met")),
                "decision": _mean(group, "decision_time_ms"),
            }
    fig, axes = plt.subplots(2, 2, figsize=(18, 11))
    for axis, field, title, ylabel in (
        (axes[0, 0], "mean", "平均端到端延遲", "毫秒"),
        (axes[0, 1], "p95", "P95 極端延遲", "毫秒"),
        (axes[1, 0], "miss", "Deadline 違約率", "%"),
        (axes[1, 1], "decision", "策略決策本身的時間", "毫秒"),
    ):
        ordered = sorted(data, key=lambda name: data[name][field])
        values = [data[name][field] for name in ordered]
        bars = axis.barh([STRATEGY_LABELS[name] for name in ordered], values, color=[_color(name) for name in ordered])
        axis.set_title(title)
        axis.set_xlabel(ylabel)
        axis.grid(axis="x", alpha=0.25)
        for bar, value in zip(bars, values):
            axis.text(max(value, 1e-6), bar.get_y() + bar.get_height() / 2, f"{value:.2f}", va="center", fontsize=8)
    fig.suptitle("第一層：八種策略的正常環境基準", fontsize=16)
    return [_close(fig, output / "01_第一層_全策略基準.png")]


def _plot_phase_maps(rows: list[dict[str, Any]], output: Path, plt: Any) -> list[Path]:
    paths: list[Path] = []
    for grid_name, filename, x_label, y_label in (
        ("cloud_network_grid", "02_E2_Cloud網路優勢區域.png", "Cloud RTT（毫秒）", "Cloud 頻寬（Mbps）"),
        ("cpu_grid", "03_E2_CPU優勢區域.png", "Local CPU 使用率", "Edge CPU 使用率"),
    ):
        fig, axes = plt.subplots(1, 2, figsize=(20, 8))
        x_values, y_values, winners, values = _phase_grid(rows, grid_name, "latency")
        _draw_winner_map(axes[0], winners, values, x_values, y_values, FOCUS_STRATEGIES, "平均延遲最低的策略區域", x_label, y_label)
        x_values, y_values, winners, values = _phase_grid(rows, grid_name, "miss")
        _draw_winner_map(axes[1], winners, values, x_values, y_values, FOCUS_STRATEGIES, "Deadline 違約率最低的策略區域", x_label, y_label)
        from matplotlib.patches import Patch

        axes[0].legend(handles=[Patch(color=_color(name), label=STRATEGY_LABELS[name]) for name in FOCUS_STRATEGIES], ncol=2, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18))
        fig.suptitle("第二層：核心策略的 XY 優勢區域（顏色相同的格子代表同一策略）", fontsize=16)
        paths.append(_close(fig, output / filename))
    return paths


def _matrix_by_load(rows: list[dict[str, Any]], load_type: str, metric: str) -> tuple[list[float], np.ndarray]:
    subset = [row for row in rows if row.get("experiment") == "E3" and _meta(row).get("load_type") == load_type]
    rates = sorted({float(_meta(row).get("rate_per_s")) for row in subset})
    matrix = np.full((len(FOCUS_STRATEGIES), len(rates)), np.nan)
    for yi, strategy in enumerate(FOCUS_STRATEGIES):
        for xi, rate in enumerate(rates):
            group = [row for row in subset if row.get("strategy") == strategy and float(_meta(row).get("rate_per_s")) == rate]
            matrix[yi, xi] = _mean(group, "end_to_end_ms") if metric == "latency" else 100.0 * (1.0 - _mean(group, "deadline_met"))
    return rates, matrix


def _plot_load_matrix(rows: list[dict[str, Any]], output: Path, plt: Any) -> list[Path]:
    fig, axes = plt.subplots(2, 2, figsize=(19, 11))
    for row_index, (load_type, load_label) in enumerate((("login_only", "純登入"), ("login_register_mix", "登入註冊混合"))):
        for col, (metric, title, cmap) in enumerate((("latency", "平均延遲（毫秒）", "YlOrRd"), ("miss", "Deadline 違約率（%）", "YlOrRd"))):
            rates, matrix = _matrix_by_load(rows, load_type, metric)
            axis = axes[row_index, col]
            image = axis.imshow(matrix, aspect="auto", interpolation="nearest", cmap=cmap)
            axis.set_title(f"{load_label}：{title}")
            axis.set_xticks(range(len(rates)), [f"{rate:g}" for rate in rates])
            axis.set_yticks(range(len(FOCUS_STRATEGIES)), [STRATEGY_LABELS[name] for name in FOCUS_STRATEGIES])
            axis.set_xlabel("每秒到達任務數")
            for yi in range(matrix.shape[0]):
                for xi in range(matrix.shape[1]):
                    if np.isfinite(matrix[yi, xi]):
                        text = f"{matrix[yi, xi]:.0f}" if metric == "latency" else f"{matrix[yi, xi]:.0f}%"
                        axis.text(xi, yi, text, ha="center", va="center", fontsize=8)
            fig.colorbar(image, ax=axis, shrink=0.85)
    fig.suptitle("第二層：核心策略在不同負載下的表現矩陣", fontsize=16)
    return [_close(fig, output / "04_E3_核心策略負載矩陣.png")]


def _plot_conflict_matrix(rows: list[dict[str, Any]], output: Path, plt: Any) -> list[Path]:
    subset = [row for row in rows if row.get("experiment") == "E4"]
    metadata: dict[str, dict[str, Any]] = {}
    for row in subset:
        metadata.setdefault(str(row.get("scenario")), _meta(row))
    cpu = list(dict.fromkeys(meta.get("matrix_row", "") for meta in metadata.values()))
    network = list(dict.fromkeys(meta.get("matrix_col", "") for meta in metadata.values()))
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))
    for axis, metric, title in ((axes[0], "latency", "平均延遲最低的策略"), (axes[1], "miss", "Deadline 違約率最低的策略")):
        winners = np.full((len(cpu), len(network)), -1, dtype=int)
        values = np.full((len(cpu), len(network)), np.nan)
        for yi, cpu_label in enumerate(cpu):
            for xi, network_label in enumerate(network):
                scenario_names = [name for name, meta in metadata.items() if meta.get("matrix_row") == cpu_label and meta.get("matrix_col") == network_label]
                scores = {}
                for strategy in FOCUS_STRATEGIES:
                    group = [row for row in subset if row.get("scenario") in scenario_names and row.get("strategy") == strategy]
                    scores[strategy] = _mean(group, "end_to_end_ms") if metric == "latency" else 100.0 * (1.0 - _mean(group, "deadline_met"))
                winner = min((name for name, value in scores.items() if np.isfinite(value)), key=lambda name: scores[name])
                winners[yi, xi] = FOCUS_STRATEGIES.index(winner)
                values[yi, xi] = scores[winner]
        _draw_winner_map(axis, winners, values, list(range(len(network))), list(range(len(cpu))), FOCUS_STRATEGIES, title, "網路情境", "CPU 情境", network)
        axis.set_yticks(range(len(cpu)), cpu)
    from matplotlib.patches import Patch

    axes[0].legend(handles=[Patch(color=_color(name), label=STRATEGY_LABELS[name]) for name in FOCUS_STRATEGIES], ncol=2, fontsize=8, loc="upper center", bbox_to_anchor=(1.05, -0.18))
    fig.suptitle("第二層：核心策略在 CPU × 網路衝突情境的優勢區域", fontsize=16)
    return [_close(fig, output / "05_E4_核心策略衝突矩陣.png")]


def _plot_dynamic_heatmap(rows: list[dict[str, Any]], output: Path, plt: Any) -> list[Path]:
    subset = [row for row in rows if row.get("experiment") == "E5"]
    scenarios: list[tuple[str, str]] = []
    seen: set[str] = set()
    for row in subset:
        scenario = str(row.get("scenario"))
        if scenario not in seen:
            seen.add(scenario)
            scenarios.append((scenario, str(_meta(row).get("event_name_zh", scenario))))
    fig, axes = plt.subplots(2, 2, figsize=(20, 11))
    for axis, (scenario, label) in zip(axes.flat, scenarios):
        group = [row for row in subset if row.get("scenario") == scenario]
        times = np.asarray([_number(row, "arrival_ms") for row in group], dtype=float)
        edges = np.linspace(float(np.nanmin(times)), float(np.nanmax(times)) + 1.0, 13)
        matrix = np.full((len(FOCUS_STRATEGIES), 12), np.nan)
        for yi, strategy in enumerate(FOCUS_STRATEGIES):
            policy = [row for row in group if row.get("strategy") == strategy]
            for xi, (left, right) in enumerate(zip(edges[:-1], edges[1:])):
                cell = [row for row in policy if left <= _number(row, "arrival_ms") < right]
                if cell:
                    matrix[yi, xi] = 100.0 * np.mean([row.get("chosen_node") != "local" for row in cell])
        image = axis.imshow(matrix, aspect="auto", interpolation="nearest", cmap="PuBuGn", vmin=0.0, vmax=100.0)
        axis.set_title(label)
        axis.set_xticks(range(12), [f"{int((left + right) / 2)}" for left, right in zip(edges[:-1], edges[1:])], rotation=45, ha="right")
        axis.set_yticks(range(len(FOCUS_STRATEGIES)), [STRATEGY_LABELS[name] for name in FOCUS_STRATEGIES])
        axis.set_xlabel("任務到達時間（毫秒）")
        axis.set_ylabel("策略")
        for yi in range(matrix.shape[0]):
            for xi in range(matrix.shape[1]):
                if np.isfinite(matrix[yi, xi]):
                    axis.text(xi, yi, f"{matrix[yi, xi]:.0f}%", ha="center", va="center", fontsize=7)
        fig.colorbar(image, ax=axis, shrink=0.85, label="遠端卸載比例（%）")
    for axis in list(axes.flat)[len(scenarios):]:
        axis.axis("off")
    fig.suptitle("第二層：核心策略在突發事件中的反應熱圖（不使用重疊折線）", fontsize=16)
    return [_close(fig, output / "06_E5_核心策略動態熱圖.png")]


def plot_two_layer_suite(task_csv: str | Path, output_dir: str | Path) -> list[Path]:
    rows = _read_rows(task_csv)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    plt = _setup_matplotlib()
    paths: list[Path] = []
    paths.extend(_plot_baseline(rows, output, plt))
    paths.extend(_plot_phase_maps(rows, output, plt))
    paths.extend(_plot_load_matrix(rows, output, plt))
    paths.extend(_plot_conflict_matrix(rows, output, plt))
    paths.extend(_plot_dynamic_heatmap(rows, output, plt))
    manifest = {
        "figure_count": len(paths),
        "figures": [path.name for path in paths],
        "language": "繁體中文",
        "full_baseline_strategies": list(STRATEGIES),
        "focused_strategies": list(FOCUS_STRATEGIES),
        "principle": "所有策略都執行；主圖聚焦核心策略，完整比較保留在原始資料與附錄表格。",
        "line_charts": 0,
        "chart_semantics": {
            "E1": "全策略水平長條圖",
            "E2": "核心策略 XY 優勢區域圖",
            "E3": "核心策略負載矩陣",
            "E4": "核心策略衝突矩陣",
            "E5": "核心策略動態熱圖",
        },
    }
    (output / "two_layer_plot_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return paths
