"""Clear Traditional-Chinese charts for the final E1--E5 study."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from edgecloud.plotting import STRATEGY_COLORS


STRATEGY_LABELS = {
    "local": "Local 固定本地",
    "edge": "Edge 固定邊緣",
    "cloud": "Cloud 固定雲端",
    "rule": "Rule 門檻規則",
    "state": "State 成本估算",
    "dqn": "DQN",
    "ddqn": "DDQN",
    "smart_edgeoffload": "Smart 預測啟發式",
}
EN_STRATEGY_LABELS = {
    "local": "Local-only",
    "edge": "Edge-only",
    "cloud": "Cloud-only",
    "rule": "Rule-based",
    "state": "State-based",
    "dqn": "DQN",
    "ddqn": "DDQN",
    "smart_edgeoffload": "Smart EdgeOffload",
}
E3_EN_SCENARIO_LABELS = {
    "S01": "S01 Bandwidth\ngradually decreases",
    "S02": "S02 Sudden network\ncongestion",
    "S03": "S03 Periodic bandwidth\nfluctuation",
    "S04": "S04 RTT\nfluctuation",
}
E5_EN_SCENARIO_LABELS = {
    "compound_anomaly": "Compound anomaly:\nEdge busy + Cloud bandwidth decrease",
    "cloud_outage_offline_login": "Cloud outage:\noffline login with cache",
    "registration_sync_recovery": "Registration sync:\nnetwork recovery",
}
EN_STRATEGY_TICK_LABELS = {
    "local": "Local-\nonly",
    "edge": "Edge-\nonly",
    "cloud": "Cloud-\nonly",
    "rule": "Rule-\nbased",
    "state": "State-\nbased",
    "dqn": "DQN",
    "ddqn": "DDQN",
    "smart_edgeoffload": "Smart\nEdgeOffload",
}
STRATEGIES = tuple(STRATEGY_LABELS)
COMPONENTS = (
    ("decision_time_ms", "策略決策", "#6c757d"),
    ("transfer_ms", "資料傳輸", "#e76f51"),
    ("queue_wait_ms", "排隊等待", "#f4a261"),
    ("compute_ms", "模型運算", "#2a9d8f"),
    ("post_inference_ms", "辨識後處理", "#457b9d"),
)

# These windows mirror the event masks in edgecloud.workloads.NetworkTraceProfile.
# The scenario metadata keeps a common 70--150 s reporting label, while the
# simulator uses mode-specific windows for the actual network trace.
E5_EVENT_WINDOWS_MS = {
    "compound_anomaly": (0.31 * 240_000.0, 0.63 * 240_000.0),
    "cloud_outage_offline_login": (0.29 * 240_000.0, 0.54 * 240_000.0),
    "registration_sync_recovery": (0.38 * 240_000.0, 0.65 * 240_000.0),
}
E5_TRACE_END_MS = 240_000.0
E5_AVAILABILITY_BIN_MS = 30_000.0
E5_RECOVERY_WINDOW_MS = 30_000.0
E5_STABLE_AVAILABILITY = 0.95
E5_STABLE_LATENCY_FACTOR = 1.10


def _read_rows(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _meta(row: dict[str, Any]) -> dict[str, Any]:
    try:
        value = json.loads(row.get("metadata", "{}"))
    except (TypeError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _number(row: dict[str, Any], field: str, default: float = float("nan")) -> float:
    try:
        return float(row.get(field, default))
    except (TypeError, ValueError):
        return default


def _values(rows: list[dict[str, Any]], field: str) -> np.ndarray:
    values = np.asarray([_number(row, field) for row in rows], dtype=float)
    return values[np.isfinite(values)]


def _mean(rows: list[dict[str, Any]], field: str) -> float:
    values = _values(rows, field)
    return float(np.mean(values)) if len(values) else float("nan")


def _p95(rows: list[dict[str, Any]], field: str) -> float:
    values = _values(rows, field)
    return float(np.percentile(values, 95)) if len(values) else float("nan")


def _label(strategy: str) -> str:
    return STRATEGY_LABELS.get(strategy, strategy)


def _label_en(strategy: str) -> str:
    return EN_STRATEGY_LABELS.get(strategy, strategy)


def _label_en_tick(strategy: str) -> str:
    return EN_STRATEGY_TICK_LABELS.get(strategy, _label_en(strategy))


def _color(strategy: str) -> str:
    return STRATEGY_COLORS.get(strategy, "#555555")


def _setup_matplotlib() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = [
        "Microsoft JhengHei",
        "Microsoft YaHei",
        "Noto Sans CJK TC",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def _close(fig: Any, path: Path) -> Path:
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    # Passing a binary handle avoids an intermittent Windows/Pillow
    # ``Invalid argument`` when several PNGs with Traditional-Chinese names
    # are overwritten in one Matplotlib process.
    with path.open("wb") as handle:
        fig.savefig(handle, format="png", dpi=180, bbox_inches="tight")
    import matplotlib.pyplot as plt

    plt.close(fig)
    return path


def _finite_group(rows: list[dict[str, Any]], strategy: str) -> list[dict[str, Any]]:
    return [row for row in rows if row.get("strategy") == strategy]


def _e1_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    subset = [row for row in rows if row.get("experiment") == "E1"]
    result: list[dict[str, Any]] = []
    for row in subset:
        # Exclude the declared ten-task warm-up from the main E1 comparison.
        try:
            index = int(str(row.get("task_id", "")).rsplit("_", 1)[-1])
        except (TypeError, ValueError):
            index = 999
        if index >= 10:
            result.append(row)
    return result or subset


def _plot_e1(rows: list[dict[str, Any]], output: Path, plt: Any) -> list[Path]:
    subset = _e1_rows(rows)
    stats = {}
    for strategy in STRATEGIES:
        group = _finite_group(subset, strategy)
        if group:
            stats[strategy] = {
                "mean": _mean(group, "end_to_end_ms"),
                "p95": _p95(group, "end_to_end_ms"),
                "decision": _mean(group, "decision_time_ms"),
                "compute": _mean(group, "compute_ms"),
            }
    paths: list[Path] = []
    fig, axes = plt.subplots(2, 2, figsize=(18, 10))
    specs = (
        ("mean", "Mean login latency\n(ms)", 250.0),
        ("p95", "P95 login latency\n(ms)", 250.0),
        ("decision", "Decision time\n(ms)", 0.0),
        ("compute", "Model computation\ntime (ms)", 0.0),
    )
    for axis, (field, ylabel, y_min) in zip(axes.flat, specs):
        ordered = sorted(stats, key=lambda name: stats[name][field])
        values = [stats[name][field] for name in ordered]
        bars = axis.bar(range(len(ordered)), values, color=[_color(name) for name in ordered])
        axis.set_ylabel(ylabel, fontsize=16)
        axis.set_xticks(range(len(ordered)), [_label_en_tick(name) for name in ordered], rotation=0, ha="center")
        axis.tick_params(axis="both", labelsize=14)
        y_max = max(values) * 1.16 if values else 1.0
        axis.set_ylim(y_min, max(y_min + 1.0, y_max))
        axis.ticklabel_format(axis="y", style="plain", useOffset=False)
        axis.grid(axis="y", alpha=0.25)
        label_padding = max((axis.get_ylim()[1] - axis.get_ylim()[0]) * 0.015, 0.002)
        for bar, value in zip(bars, values):
            axis.text(bar.get_x() + bar.get_width() / 2, value + label_padding, f"{value:.2f}", ha="center", va="bottom", fontsize=14, rotation=0)
    paths.append(_close(fig, output / "01_E1_正常登入效能.png"))

    fig, axis = plt.subplots(figsize=(17, 8))
    names = list(stats)
    bottom = np.zeros(len(names))
    component_rows = [row for row in subset if row.get("strategy") in names]
    component_values: list[tuple[str, str, str, np.ndarray]] = []
    for field, label, color in COMPONENTS:
        values = np.asarray([_mean(_finite_group(component_rows, name), field) for name in names])
        component_values.append((field, label, color, values))
    total_values = np.nansum(np.vstack([item[3] for item in component_values]), axis=0)
    small_label_count = np.zeros(len(names), dtype=int)
    for field, label, color, values in component_values:
        component_label = {
            "策略決策": "Decision",
            "資料傳輸": "Data transfer",
            "排隊等待": "Queueing",
            "模型運算": "Model inference",
            "辨識後處理": "Post-processing",
        }.get(label, label)
        bars = axis.bar([_label_en_tick(name) for name in names], values, bottom=bottom, label=component_label, color=color)
        for index, (bar, value, previous) in enumerate(zip(bars, values, bottom)):
            if not np.isfinite(value) or value <= 0.0:
                continue
            # Decision overhead is intentionally shown in the legend but its
            # sub-millisecond labels make the component chart noisy.
            if field == "decision_time_ms" or value < 5.0:
                continue
            # Large blocks get an in-block label. Very small but non-zero
            # blocks (for example 0.01 ms of decision time) get a callout so
            # their number remains readable instead of disappearing at the
            # baseline.
            if value < 8.0:
                callout_level = small_label_count[index]
                axis.annotate(
                    f"{value:.2f}",
                    xy=(bar.get_x() + bar.get_width() / 2.0, previous + value / 2.0),
                    xytext=(
                        bar.get_x() + bar.get_width() / 2.0,
                        total_values[index] + 10.0 + 12.0 * callout_level,
                    ),
                    textcoords="data",
                    ha="center",
                    va="bottom",
                    fontsize=13,
                    color="black",
                    bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "alpha": 0.82, "edgecolor": color, "linewidth": 0.5},
                    arrowprops={"arrowstyle": "-", "color": color, "linewidth": 0.7},
                )
                # Place tiny values above the complete stack, instead of on
                # top of another small segment near the baseline.
                small_label_count[index] += 1
            else:
                text_color = "white" if color in {"#2a9d8f", "#457b9d", "#6c757d"} else "black"
                axis.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    previous + value / 2.0,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=13,
                    color=text_color,
                    fontweight="bold",
                )
        bottom += np.nan_to_num(values)
    axis.set_ylim(0.0, float(np.nanmax(total_values)) * 1.16 + 5.0)
    axis.set_ylabel("Mean latency\n(ms)", fontsize=17)
    axis.tick_params(axis="both", labelsize=14)
    axis.tick_params(axis="x", labelrotation=0)
    axis.legend(ncol=5, fontsize=14)
    axis.grid(axis="y", alpha=0.25)
    paths.append(_close(fig, output / "02_E1_延遲組成.png"))
    return paths


def _quality_metrics(rows: list[dict[str, Any]]) -> dict[str, float]:
    genuine = [row for row in rows if _number(row, "is_genuine", 0.0) == 1.0]
    impostor = [row for row in rows if _number(row, "is_genuine", 0.0) == 0.0]
    accepted_genuine = sum(_number(row, "authentication_accepted", 0.0) == 1.0 for row in genuine)
    accepted_impostor = sum(_number(row, "authentication_accepted", 0.0) == 1.0 for row in impostor)
    system_fail = sum(_number(row, "success", 0.0) == 0.0 for row in rows)
    tar = accepted_genuine / len(genuine) if genuine else float("nan")
    far = accepted_impostor / len(impostor) if impostor else float("nan")
    return {
        "TAR": tar,
        "FRR": 1.0 - tar if np.isfinite(tar) else float("nan"),
        "FAR": far,
        "系統失敗率": system_fail / len(rows) if rows else float("nan"),
    }


def _face_benchmark_profiles() -> dict[str, dict[str, Any]]:
    path = Path(__file__).resolve().parents[1] / "configs" / "face_benchmark.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    profiles = payload.get("profiles", {})
    return profiles if isinstance(profiles, dict) else {}


def _plot_e2(rows: list[dict[str, Any]], output: Path, plt: Any) -> list[Path]:
    subset = [row for row in rows if row.get("experiment") == "E2"]
    metrics = {strategy: _quality_metrics(_finite_group(subset, strategy)) for strategy in STRATEGIES}
    profiles = _face_benchmark_profiles()
    endpoints = (
        ("local", "Local", "small", "MFN_S8_V1", "#6c757d"),
        ("edge", "Edge", "medium", "MobileFaceNet", "#e41a1c"),
        ("cloud", "Cloud", "large", "GhostNet ×1.3", "#ff8c00"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(19, 11))

    # Top-left: the measured model-cost difference is the useful E2 signal.
    names = [item[1] for item in endpoints]
    x = np.arange(len(endpoints))
    p50 = [float(profiles.get(item[2], {}).get("inference_p50_ms", float("nan"))) for item in endpoints]
    p95 = [float(profiles.get(item[2], {}).get("inference_p95_ms", float("nan"))) for item in endpoints]
    width = 0.34
    bars_p50 = axes[0, 0].bar(x - width / 2, p50, width, label="P50 推論時間", color="#2a9d8f")
    bars_p95 = axes[0, 0].bar(x + width / 2, p95, width, label="P95 推論時間", color="#457b9d")
    for bars in (bars_p50, bars_p95):
        for bar in bars:
            value = bar.get_height()
            axes[0, 0].text(bar.get_x() + bar.get_width() / 2, value + max(p95) * 0.02, f"{value:.1f}", ha="center", fontsize=9)
    axes[0, 0].set_title("三個端點的實測模型推論時間")
    axes[0, 0].set_ylabel("毫秒")
    axes[0, 0].set_xticks(x, names)
    axes[0, 0].legend(fontsize=9)
    axes[0, 0].grid(axis="y", alpha=0.25)
    axes[0, 0].ticklabel_format(axis="y", style="plain", useOffset=False)

    # Top-right: keep the quality result, but present it as exact values rather
    # than a flat bar chart that visually exaggerates no difference.
    axes[0, 1].axis("off")
    table_data = []
    for node, label, profile_name, model_name, _ in endpoints:
        profile = profiles.get(profile_name, {})
        table_data.append([
            label,
            model_name,
            f"{float(profile.get('tar', metrics.get(node, {}).get('TAR', float('nan')))) * 100:.2f}%",
            f"{float(profile.get('fnmr', metrics.get(node, {}).get('FRR', float('nan')))) * 100:.2f}%",
            f"{float(profile.get('fmr', metrics.get(node, {}).get('FAR', float('nan')))) * 100:.2f}%",
        ])
    axes[0, 1].set_title("LFW／InsightFace 實測驗證品質（1:1）")
    table = axes[0, 1].table(
        cellText=table_data,
        colLabels=["端點", "目標模型", "TAR 合法通過", "FRR 合法拒絕", "FAR 冒用通過"],
        cellLoc="center",
        colLoc="center",
        loc="center",
        bbox=[0.02, 0.30, 0.96, 0.45],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    axes[0, 1].text(
        0.5,
        0.18,
        "目前 LFW 保留子集的三個校準模型品質相同；\n差異主要出現在推論時間與卸載路徑，這不是繪圖遺失資料。",
        ha="center",
        va="center",
        fontsize=10,
        transform=axes[0, 1].transAxes,
    )

    # Bottom-left: system-level latency remains a strategy comparison.
    names_strategy = [name for name in STRATEGIES if metrics[name]["TAR"] == metrics[name]["TAR"]]
    x_strategy = np.arange(len(names_strategy))
    mean_latency = [_mean(_finite_group(subset, name), "end_to_end_ms") for name in names_strategy]
    p95_latency = [_p95(_finite_group(subset, name), "end_to_end_ms") for name in names_strategy]
    bars = axes[1, 0].bar(x_strategy, mean_latency, color=[_color(name) for name in names_strategy])
    axes[1, 0].set_title("E2 策略的平均登入完成時間")
    axes[1, 0].set_ylabel("毫秒")
    axes[1, 0].set_xticks(x_strategy, [_label(name) for name in names_strategy], rotation=28, ha="right")
    axes[1, 0].grid(axis="y", alpha=0.25)
    axes[1, 0].ticklabel_format(axis="y", style="plain", useOffset=False)
    for bar, value, p95_value in zip(bars, mean_latency, p95_latency):
        axes[1, 0].text(bar.get_x() + bar.get_width() / 2, value + 5, f"{value:.1f}\nP95 {p95_value:.1f}", ha="center", va="bottom", fontsize=8)

    # Bottom-right: show what each policy actually selected in E2.
    node_colors = {"local": "#6c757d", "edge": "#e41a1c", "cloud": "#ff8c00"}
    choice = {node: [] for node in ("local", "edge", "cloud")}
    for name in names_strategy:
        group = _finite_group(subset, name)
        total = max(1, len(group))
        for node in choice:
            choice[node].append(100.0 * sum(row.get("chosen_node") == node for row in group) / total)
    bottom = np.zeros(len(names_strategy))
    for node in ("local", "edge", "cloud"):
        values = np.asarray(choice[node])
        axes[1, 1].bar(x_strategy, values, bottom=bottom, label=node.title(), color=node_colors[node])
        bottom += values
    axes[1, 1].set_title("E2 各策略實際選擇哪個端點")
    axes[1, 1].set_ylabel("選擇比例（%）")
    axes[1, 1].set_xticks(x_strategy, [_label(name) for name in names_strategy], rotation=28, ha="right")
    axes[1, 1].set_ylim(0, 100)
    axes[1, 1].legend(fontsize=9, ncol=3)
    axes[1, 1].grid(axis="y", alpha=0.25)

    fig.suptitle("E2 1:1 人臉驗證：品質與系統效能分開看，避免把平線誤判成無結果", fontsize=15)
    return [_close(fig, output / "03_E2_實測人臉驗證品質.png")]


def _time_bins(group: list[dict[str, Any]], bins: int = 12) -> tuple[np.ndarray, np.ndarray]:
    if not group:
        return np.asarray([]), np.asarray([])
    times = np.asarray([_number(row, "arrival_ms") for row in group], dtype=float)
    finite = times[np.isfinite(times)]
    if not len(finite):
        return np.asarray([]), np.asarray([])
    edges = np.linspace(float(finite.min()), float(finite.max()) + 1.0, bins + 1)
    xs: list[float] = []
    ys: list[float] = []
    for left, right in zip(edges[:-1], edges[1:]):
        selected = [row for row in group if left <= _number(row, "arrival_ms") < right]
        values = _values(selected, "end_to_end_ms")
        if len(values):
            xs.append((left + right) / 2.0 / 1000.0)
            ys.append(float(np.mean(values)))
    return np.asarray(xs), np.asarray(ys)


def _plot_e3(rows: list[dict[str, Any]], output: Path, plt: Any) -> list[Path]:
    subset = [row for row in rows if row.get("experiment") == "E3"]
    scenarios: list[tuple[str, str]] = []
    seen: set[str] = set()
    for row in subset:
        name = str(row.get("scenario"))
        if name not in seen:
            seen.add(name)
            scenarios.append((name, str(_meta(row).get("description_zh", name))))
    scenarios.sort(key=lambda item: next((_meta(row).get("trace_order", 999) for row in subset if row.get("scenario") == item[0]), 999))
    fig, axes = plt.subplots(2, 2, figsize=(19, 12), sharex=False)
    line_styles = {
        "local": "-",
        "edge": "--",
        "cloud": "-.",
        "rule": ":",
        "state": (0, (6, 1, 1, 1)),
        "dqn": (0, (3, 1, 1, 1)),
        "ddqn": (0, (1, 1)),
        "smart_edgeoffload": (0, (8, 2)),
    }
    markers = {
        "local": "o",
        "edge": "s",
        "cloud": "^",
        "rule": "D",
        "state": "P",
        "dqn": "X",
        "ddqn": "*",
        "smart_edgeoffload": "v",
    }
    for axis, (scenario, label) in zip(axes.flat, scenarios):
        for strategy_index, strategy in enumerate(STRATEGIES):
            x, y = _time_bins([row for row in subset if row.get("scenario") == scenario and row.get("strategy") == strategy])
            if len(x):
                # Different dash patterns and staggered marker positions keep
                # equal or near-equal strategies visually distinguishable
                # without changing the underlying values.
                mark_positions = list(range(strategy_index % 3, len(x), 3))
                if not mark_positions:
                    mark_positions = [min(strategy_index, len(x) - 1)]
                axis.plot(
                    x,
                    y,
                    marker=markers[strategy],
                    markevery=mark_positions,
                    markersize=5.0,
                    markeredgecolor="white",
                    markeredgewidth=0.45,
                    linewidth=1.9,
                    linestyle=line_styles[strategy],
                    label=_label_en(strategy),
                    color=_color(strategy),
                    zorder=2 + strategy_index,
                )
        axis.set_xlabel("Time (s)", fontsize=16)
        axis.set_ylabel("Mean login latency\n(ms)", fontsize=16)
        axis.tick_params(axis="both", labelsize=14)
        scenario_key = str(scenario).split("_", 1)[0].upper()
        axis.text(
            0.01,
            0.98,
            E3_EN_SCENARIO_LABELS.get(scenario_key, label),
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontsize=15,
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "alpha": 0.78, "edgecolor": "none"},
        )
        axis.grid(alpha=0.25)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=14, bbox_to_anchor=(0.5, -0.03))
    return [_close(fig, output / "04_E3_S01至S04_動態網路八策略.png")]


def _ordered_e3_scenarios(rows: list[dict[str, Any]]) -> list[tuple[str, str]]:
    subset = [row for row in rows if row.get("experiment") == "E3"]
    scenarios: list[tuple[str, str]] = []
    seen: set[str] = set()
    for row in subset:
        name = str(row.get("scenario"))
        if name in seen:
            continue
        seen.add(name)
        scenarios.append((name, str(_meta(row).get("description_zh", name))))
    scenarios.sort(key=lambda item: next((_meta(row).get("trace_order", 999) for row in subset if row.get("scenario") == item[0]), 999))
    return scenarios


def endpoint_selection_table(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the complete Local/Edge/Cloud action distribution for E3."""

    subset = [row for row in rows if row.get("experiment") == "E3"]
    result: list[dict[str, Any]] = []
    for scenario, label in _ordered_e3_scenarios(rows):
        for strategy in STRATEGIES:
            group = [row for row in subset if row.get("scenario") == scenario and row.get("strategy") == strategy]
            total = len(group)
            if not total:
                continue
            result.append(
                {
                    "動態情境": label,
                    "策略": _label(strategy),
                    "Local選擇比例": sum(row.get("chosen_node") == "local" for row in group) / total,
                    "Edge選擇比例": sum(row.get("chosen_node") == "edge" for row in group) / total,
                    "Cloud選擇比例": sum(row.get("chosen_node") == "cloud" for row in group) / total,
                    "樣本數": total,
                }
            )
    return result


def _plot_e3_endpoint_selection(rows: list[dict[str, Any]], output: Path, plt: Any) -> list[Path]:
    table = endpoint_selection_table(rows)
    scenarios = _ordered_e3_scenarios(rows)
    fig, axes = plt.subplots(2, 2, figsize=(19, 12), sharey=True)
    node_specs = (
        ("Local選擇比例", "Local", "#7f7f7f"),
        ("Edge選擇比例", "Edge", "#d7191c"),
        ("Cloud選擇比例", "Cloud", "#f07c00"),
    )
    x = np.arange(len(STRATEGIES))
    for axis, (scenario, label) in zip(axes.flat, scenarios):
        scenario_rows = [row for row in table if row["動態情境"] == label]
        bottom = np.zeros(len(STRATEGIES), dtype=float)
        for field, node_label, color in node_specs:
            values = np.asarray(
                [next((float(row[field]) * 100.0 for row in scenario_rows if row["策略"] == _label(strategy)), 0.0) for strategy in STRATEGIES],
                dtype=float,
            )
            axis.bar(x, values, bottom=bottom, color=color, label=node_label)
            bottom += values
        scenario_key = str(scenario).split("_", 1)[0].upper()
        axis.text(
            0.02,
            0.96,
            E3_EN_SCENARIO_LABELS.get(scenario_key, label),
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontsize=15,
            fontweight="bold",
            bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none", "pad": 3},
        )
        axis.set_ylim(0.0, 100.0)
        axis.set_xticks(x, [_label_en_tick(strategy) for strategy in STRATEGIES], rotation=0, ha="center")
        axis.set_ylabel("Endpoint selection\n(%)", fontsize=16)
        axis.tick_params(axis="both", labelsize=14)
        axis.grid(axis="y", alpha=0.25)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.03), fontsize=14)
    return [_close(fig, output / "08_E3_端點選擇分布.png")]


def _heatmap(
    axis: Any,
    matrix: np.ndarray,
    row_labels: list[str],
    col_labels: list[str],
    title: str | None,
    cmap: str = "YlGnBu",
    fmt: str = ".1f",
    textsize: int = 8,
    ticksize: int = 10,
    colorbar_label: str | None = None,
) -> None:
    image = axis.imshow(matrix, aspect="auto", cmap=cmap)
    if title:
        axis.set_title(title)
    axis.set_xticks(range(len(col_labels)), col_labels, rotation=0, ha="center")
    axis.set_yticks(range(len(row_labels)), row_labels)
    axis.tick_params(axis="both", labelsize=ticksize)
    for yi in range(matrix.shape[0]):
        for xi in range(matrix.shape[1]):
            if np.isfinite(matrix[yi, xi]):
                axis.text(xi, yi, format(matrix[yi, xi], fmt), ha="center", va="center", fontsize=textsize)
    colorbar = axis.figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    if colorbar_label:
        colorbar.ax.set_ylabel(colorbar_label, fontsize=ticksize)
        colorbar.ax.tick_params(labelsize=ticksize)


def _plot_e4(rows: list[dict[str, Any]], output: Path, plt: Any) -> list[Path]:
    subset = [row for row in rows if row.get("experiment") == "E4"]
    rates = sorted({_meta(row).get("rate_per_s") for row in subset})
    rate_labels = [f"{float(rate):g}" for rate in rates]
    latency = np.full((len(STRATEGIES), len(rates)), np.nan)
    miss = np.full_like(latency, np.nan)
    for yi, strategy in enumerate(STRATEGIES):
        for xi, rate in enumerate(rates):
            group = [row for row in subset if row.get("strategy") == strategy and _meta(row).get("rate_per_s") == rate]
            latency[yi, xi] = _mean(group, "end_to_end_ms")
            miss[yi, xi] = 100.0 * (1.0 - _mean(group, "deadline_met"))
    fig, axes = plt.subplots(1, 2, figsize=(19, 9))
    _heatmap(
        axes[0],
        latency,
        [_label_en(name) for name in STRATEGIES],
        rate_labels,
        None,
        textsize=14,
        ticksize=14,
        colorbar_label="Mean completion time\n(ms)",
    )
    _heatmap(
        axes[1],
        miss,
        [_label_en(name) for name in STRATEGIES],
        rate_labels,
        None,
        cmap="YlOrRd",
        fmt=".1f",
        textsize=14,
        ticksize=14,
        colorbar_label="Deadline miss rate\n(%)",
    )
    axes[0].set_xlabel("Request rate\n(requests/s)", fontsize=16)
    axes[1].set_xlabel("Request rate\n(requests/s)", fontsize=16)
    axes[0].set_ylabel("Strategy", fontsize=16)
    axes[1].set_ylabel("Strategy", fontsize=16)
    return [_close(fig, output / "05_E4_負載擴展與飽和熱圖.png")]


def queue_time_table(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return mean and P95 queue wait by strategy and arrival rate."""

    subset = [row for row in rows if row.get("experiment") == "E4"]
    rates = sorted({_meta(row).get("rate_per_s") for row in subset if _meta(row).get("rate_per_s") is not None})
    result: list[dict[str, Any]] = []
    for rate in rates:
        for strategy in STRATEGIES:
            group = [
                row for row in subset
                if row.get("strategy") == strategy and _meta(row).get("rate_per_s") == rate
            ]
            if not group:
                continue
            result.append(
                {
                    "請求率_次每秒": float(rate),
                    "策略": _label(strategy),
                    "平均排隊時間_毫秒": _mean(group, "queue_wait_ms"),
                    "P95排隊時間_毫秒": _p95(group, "queue_wait_ms"),
                    "樣本數": len(group),
                }
            )
    return result


def _plot_e4_queue_time(rows: list[dict[str, Any]], output: Path, plt: Any) -> list[Path]:
    table = queue_time_table(rows)
    rates = sorted({float(row["請求率_次每秒"]) for row in table})
    fig, axes = plt.subplots(1, 2, figsize=(20, 9), sharex=True)
    for axis, metric, title in (
        (axes[0], "平均排隊時間_毫秒", "Mean queue time\n(ms)"),
        (axes[1], "P95排隊時間_毫秒", "P95 queue time\n(ms)"),
    ):
        for strategy in STRATEGIES:
            values = []
            for rate in rates:
                match = next(
                    (
                        row[metric]
                        for row in table
                        if row["策略"] == _label(strategy) and float(row["請求率_次每秒"]) == rate
                    ),
                    float("nan"),
                )
                values.append(float(match))
            axis.plot(
                rates,
                values,
                marker="o",
                linewidth=1.8,
                label=_label_en(strategy),
                color=_color(strategy),
            )
        axis.set_xlabel("Request rate\n(requests/s)", fontsize=16)
        axis.set_ylabel(title, fontsize=16)
        axis.set_xticks(rates)
        axis.tick_params(axis="both", labelsize=14)
        axis.grid(alpha=0.25)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.10), fontsize=14)
    return [_close(fig, output / "09_E4_排隊時間與負載.png")]


def _plot_e5(rows: list[dict[str, Any]], output: Path, plt: Any) -> list[Path]:
    subset = [row for row in rows if row.get("experiment") == "E5"]
    scenarios = []
    for row in subset:
        if row.get("scenario") not in scenarios:
            scenarios.append(row.get("scenario"))
    latency = np.full((len(scenarios), len(STRATEGIES)), np.nan)
    failure = np.full_like(latency, np.nan)
    for yi, scenario in enumerate(scenarios):
        for xi, strategy in enumerate(STRATEGIES):
            group = [row for row in subset if row.get("scenario") == scenario and row.get("strategy") == strategy]
            latency[yi, xi] = _mean(group, "end_to_end_ms")
            failure[yi, xi] = 100.0 * (1.0 - _mean(group, "success"))
    labels = [E5_EN_SCENARIO_LABELS.get(scenario, str(next((_meta(row).get("description_zh", scenario) for row in subset if row.get("scenario") == scenario), scenario))) for scenario in scenarios]
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))
    _heatmap(
        axes[0],
        latency,
        labels,
        [_label_en_tick(name) for name in STRATEGIES],
        None,
        textsize=14,
        ticksize=14,
        colorbar_label="Mean completion time\n(ms)",
    )
    _heatmap(
        axes[1],
        failure,
        labels,
        [_label_en_tick(name) for name in STRATEGIES],
        None,
        cmap="YlOrRd",
        fmt=".1f",
        textsize=14,
        ticksize=14,
        colorbar_label="System failure rate\n(%)",
    )
    axes[0].set_xlabel("Strategy", fontsize=16)
    axes[1].set_xlabel("Strategy", fontsize=16)
    axes[0].set_ylabel("Scenario", fontsize=16)
    axes[1].set_ylabel("Scenario", fontsize=16)
    axes[0].tick_params(axis="x", labelrotation=0)
    axes[1].tick_params(axis="x", labelrotation=0)
    return [_close(fig, output / "06_E5_複合異常與恢復熱圖.png")]


def _e5_event_window(scenario: str, rows: list[dict[str, Any]]) -> tuple[float, float]:
    if scenario in E5_EVENT_WINDOWS_MS:
        return E5_EVENT_WINDOWS_MS[scenario]
    group = [row for row in rows if row.get("scenario") == scenario]
    meta = _meta(group[0]) if group else {}
    return float(meta.get("event_start_ms", 70_000.0)), float(meta.get("event_end_ms", 150_000.0))


def _ordered_e5_scenarios(rows: list[dict[str, Any]]) -> list[tuple[str, str]]:
    subset = [row for row in rows if row.get("experiment") == "E5"]
    scenarios: list[tuple[str, str]] = []
    seen: set[str] = set()
    for row in subset:
        scenario = str(row.get("scenario"))
        if scenario in seen:
            continue
        seen.add(scenario)
        scenarios.append((scenario, str(_meta(row).get("description_zh", scenario))))
    return scenarios


def _e5_availability_bins(group: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    centers: list[float] = []
    values: list[float] = []
    for left in np.arange(0.0, E5_TRACE_END_MS, E5_AVAILABILITY_BIN_MS):
        right = left + E5_AVAILABILITY_BIN_MS
        selected = [row for row in group if left <= _number(row, "arrival_ms") < right]
        if not selected:
            continue
        centers.append((left + right) / 2.0 / 1000.0)
        values.append(100.0 * _mean(selected, "success"))
    return np.asarray(centers), np.asarray(values)


def e5_recovery_table(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compute stable recovery after each mode-specific fault window.

    Recovery starts at the end of the trace event.  A strategy is considered
    recovered at the first one-second-aligned 30-second window whose pooled
    task availability is at least 95% and whose mean latency is no more than
    110% of that strategy's pre-event baseline for the same scenario.
    """

    subset = [row for row in rows if row.get("experiment") == "E5"]
    result: list[dict[str, Any]] = []
    for scenario, label in _ordered_e5_scenarios(rows):
        event_start, event_end = _e5_event_window(scenario, rows)
        scenario_rows = [row for row in subset if row.get("scenario") == scenario]
        for strategy in STRATEGIES:
            group = [row for row in scenario_rows if row.get("strategy") == strategy]
            before_event = [row for row in group if _number(row, "arrival_ms") < event_start]
            baseline_latency = _mean(before_event, "end_to_end_ms")
            recovered_at = float("nan")
            recovery_ms = float("nan")
            if np.isfinite(baseline_latency) and baseline_latency > 0.0:
                latest_start = E5_TRACE_END_MS - E5_RECOVERY_WINDOW_MS
                for window_start in np.arange(event_end, latest_start + 1.0, 1_000.0):
                    window_end = window_start + E5_RECOVERY_WINDOW_MS
                    window = [
                        row for row in group
                        if window_start <= _number(row, "arrival_ms") < window_end
                    ]
                    if not window:
                        continue
                    availability = _mean(window, "success")
                    latency = _mean(window, "end_to_end_ms")
                    if (
                        availability >= E5_STABLE_AVAILABILITY
                        and np.isfinite(latency)
                        and latency <= baseline_latency * E5_STABLE_LATENCY_FACTOR
                    ):
                        recovered_at = window_start
                        recovery_ms = max(0.0, window_start - event_end)
                        break
            result.append(
                {
                    "情境": label,
                    "策略": _label(strategy),
                    "故障開始_秒": event_start / 1000.0,
                    "故障結束_秒": event_end / 1000.0,
                    "故障前平均延遲_毫秒": baseline_latency,
                    "恢復時間_秒": recovery_ms / 1000.0 if np.isfinite(recovery_ms) else float("nan"),
                    "恢復判定可用率": E5_STABLE_AVAILABILITY,
                    "恢復判定延遲倍數": E5_STABLE_LATENCY_FACTOR,
                    "恢復窗口_秒": E5_RECOVERY_WINDOW_MS / 1000.0,
                    "恢復窗口開始_秒": recovered_at / 1000.0 if np.isfinite(recovered_at) else float("nan"),
                }
            )
    return result


def _plot_e5_availability(rows: list[dict[str, Any]], output: Path, plt: Any) -> list[Path]:
    subset = [row for row in rows if row.get("experiment") == "E5"]
    scenarios = _ordered_e5_scenarios(rows)
    fig, axes = plt.subplots(len(scenarios), 1, figsize=(18, 13), sharex=True)
    axes = np.atleast_1d(axes)
    for axis, (scenario, label) in zip(axes, scenarios):
        event_start, event_end = _e5_event_window(scenario, rows)
        for strategy in STRATEGIES:
            group = [row for row in subset if row.get("scenario") == scenario and row.get("strategy") == strategy]
            x, y = _e5_availability_bins(group)
            if len(x):
                axis.plot(x, y, marker="o", linewidth=1.7, markersize=3.5, label=_label(strategy), color=_color(strategy))
        axis.axvspan(event_start / 1000.0, event_end / 1000.0, color="#d7191c", alpha=0.10, label="故障期間")
        axis.axhline(E5_STABLE_AVAILABILITY * 100.0, color="#333333", linestyle="--", linewidth=1.0, label="95% 可用率門檻")
        axis.set_title(label)
        axis.set_ylabel("Availability（%）")
        axis.set_ylim(0.0, 105.0)
        axis.grid(alpha=0.25)
    axes[-1].set_xlabel("相對時間（秒）")
    handles, labels = axes[0].get_legend_handles_labels()
    # Keep only one copy of the event and threshold annotations in the figure legend.
    unique: dict[str, Any] = {}
    for handle, label in zip(handles, labels):
        unique.setdefault(label, handle)
    fig.legend(list(unique.values()), list(unique.keys()), loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.01), fontsize=9)
    fig.suptitle("E5 Availability 時間序列：故障期間與恢復後可用性", fontsize=16)
    return [_close(fig, output / "10_E5_Availability時間序列.png")]


def _plot_e5_recovery(rows: list[dict[str, Any]], output: Path, plt: Any) -> list[Path]:
    table = e5_recovery_table(rows)
    scenarios = [label for _, label in _ordered_e5_scenarios(rows)]
    x = np.arange(len(STRATEGIES))
    width = 0.8 / max(1, len(scenarios))
    fig, axis = plt.subplots(figsize=(19, 8))
    for index, scenario in enumerate(scenarios):
        values = np.asarray(
            [
                next(
                    (
                        float(row["恢復時間_秒"])
                        for row in table
                        if row["情境"] == scenario and row["策略"] == _label(strategy)
                    ),
                    float("nan"),
                )
                for strategy in STRATEGIES
            ],
            dtype=float,
        )
        positions = x - 0.4 + width / 2.0 + index * width
        axis.bar(positions, values, width=width, label=scenario)
    axis.set_xticks(x, [_label(strategy) for strategy in STRATEGIES], rotation=30, ha="right")
    axis.set_ylabel("恢復時間（秒）")
    axis.set_title("E5 Recovery time：故障結束後恢復至穩定狀態所需時間")
    axis.set_ylim(bottom=0.0, top=max(1.0, float(np.nanmax([bar.get_height() for bar in axis.patches], initial=0.0)) * 1.20))
    axis.grid(axis="y", alpha=0.25)
    axis.legend(fontsize=9)
    for bar in axis.patches:
        value = bar.get_height()
        if np.isfinite(value):
            axis.text(
                bar.get_x() + bar.get_width() / 2.0,
                max(value, 0.0) + 0.02,
                f"{value:.1f}",
                ha="center",
                va="bottom",
                fontsize=7,
                rotation=90,
            )
    axis.text(
        0.01,
        0.98,
        "判定：連續 30 秒 Availability >= 95%，且平均延遲 <= 故障前基準 x 1.10",
        transform=axis.transAxes,
        ha="left",
        va="top",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.85},
    )
    if all(float(row["恢復時間_秒"]) == 0.0 for row in table):
        axis.text(
            0.01,
            0.91,
            "目前三種情境皆為 0.0 秒：故障結束後第一個 30 秒視窗即符合條件",
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontsize=9,
            color="#555555",
        )
    return [_close(fig, output / "11_E5_Recovery時間.png")]


def _plot_tradeoff(rows: list[dict[str, Any]], output: Path, plt: Any) -> list[Path]:
    subset = _e1_rows(rows)
    fig, axis = plt.subplots(figsize=(10, 7))
    label_offsets = {
        "local": (8, 14),
        "edge": (8, 12),
        "cloud": (8, 10),
        "rule": (8, 32),
        "state": (8, 14),
        "dqn": (-8, 12),
        "ddqn": (-8, 12),
        "smart_edgeoffload": (-10, 48),
    }
    for strategy in STRATEGIES:
        group = _finite_group(subset, strategy)
        if not group:
            continue
        x = _mean(group, "decision_time_ms")
        y = _mean(group, "end_to_end_ms")
        axis.scatter(x, y, s=150, color=_color(strategy), edgecolor="black", linewidth=0.5)
        offset = label_offsets.get(strategy, (8, 8))
        horizontal_alignment = "right" if offset[0] < 0 else "left"
        axis.annotate(
            _label_en_tick(strategy),
            (x, y),
            xytext=offset,
            textcoords="offset points",
            fontsize=14,
            ha=horizontal_alignment,
            va="center",
            bbox={"boxstyle": "round,pad=0.16", "facecolor": "white", "alpha": 0.78, "edgecolor": "none"},
        )
    axis.set_xlabel("Decision time\n(ms)", fontsize=17)
    axis.set_ylabel("Mean login latency\n(ms)", fontsize=17)
    axis.tick_params(axis="both", labelsize=15)
    axis.grid(alpha=0.25)
    return [_close(fig, output / "07_決策成本與登入效能取捨.png")]


def _e3_cloud_thresholds(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    subset = [row for row in rows if row.get("experiment") == "E3"]
    result: list[dict[str, Any]] = []
    for scenario in sorted({row.get("scenario") for row in subset}):
        for strategy in STRATEGIES:
            group = [row for row in subset if row.get("scenario") == scenario and row.get("strategy") == strategy]
            cloud_share = sum(row.get("chosen_node") == "cloud" for row in group) / len(group) if group else float("nan")
            result.append({
                "動態情境": _meta(group[0]).get("description_zh", scenario) if group else scenario,
                "策略": _label(strategy),
                "Cloud選擇比例": cloud_share,
                "平均完成時間_毫秒": _mean(group, "end_to_end_ms"),
            })
    return result


def threshold_table(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return _e3_cloud_thresholds(rows)


def saturation_table(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    subset = [row for row in rows if row.get("experiment") == "E4"]
    rates = sorted({_meta(row).get("rate_per_s") for row in subset})
    result: list[dict[str, Any]] = []
    for strategy in STRATEGIES:
        first = None
        for rate in rates:
            group = [row for row in subset if row.get("strategy") == strategy and _meta(row).get("rate_per_s") == rate]
            miss = 1.0 - _mean(group, "deadline_met")
            if np.isfinite(miss) and miss >= 0.05:
                first = rate
                break
        result.append({"策略": _label(strategy), "Deadline違約率達5%的第一個請求率": "未達" if first is None else f"{float(first):g} 次／秒"})
    return result


def plot_redesigned_suite(task_csv: str | Path, output_dir: str | Path) -> list[Path]:
    rows = _read_rows(task_csv)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    plt = _setup_matplotlib()
    paths: list[Path] = []
    paths.extend(_plot_e1(rows, output, plt))
    paths.extend(_plot_e2(rows, output, plt))
    paths.extend(_plot_e3(rows, output, plt))
    paths.extend(_plot_e3_endpoint_selection(rows, output, plt))
    paths.extend(_plot_e4(rows, output, plt))
    paths.extend(_plot_e4_queue_time(rows, output, plt))
    paths.extend(_plot_e5(rows, output, plt))
    paths.extend(_plot_e5_availability(rows, output, plt))
    paths.extend(_plot_e5_recovery(rows, output, plt))
    paths.extend(_plot_tradeoff(rows, output, plt))
    manifest = {
        "figure_count": len(paths),
        "figures": [path.name for path in paths],
        "language": "繁體中文",
        "design": {
            "E1": "四格長條圖與延遲組成圖",
            "E2": "實測模型推論時間、1:1 品質表與端點選擇分布",
            "E3": "四個時間序列子圖與 Local／Edge／Cloud 端點選擇比例",
            "E4": "請求率×策略熱圖與排隊時間曲線",
            "E5": "異常情境×策略熱圖、Availability 時間序列與 Recovery time",
        },
        "strategy_labels": STRATEGY_LABELS,
    }
    (output / "redesigned_plot_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return paths
