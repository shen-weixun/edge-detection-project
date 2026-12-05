"""Curate a compact, report-ready figure set from a completed research_story run.

This module deliberately post-processes the verified task-level results instead
of rerunning the simulator.  It keeps the full research_story output intact and
creates a smaller folder containing two principal figures per experiment:

E1: baseline plus latency composition/P95;
E2: speed-quality scatter plus robustness degradation;
E3: performance region plus actual adaptive-node action maps;
E4: load winner heatmap plus deadline-miss curves;
E5: fault heatmap plus fault-time traces.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np


STRATEGIES = (
    "local",
    "edge",
    "cloud",
    "rule",
    "state",
    "dqn",
    "ddqn",
    "smart_edgeoffload",
)
ADAPTIVE = ("rule", "state", "dqn", "ddqn", "smart_edgeoffload")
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
STRATEGY_COLORS = {
    "local": "#7f7f7f",
    "edge": "#d7191c",
    "cloud": "#f07c00",
    "rule": "#f2c14e",
    "state": "#2ca25f",
    "dqn": "#2c7fb8",
    "ddqn": "#6a3d9a",
    "smart_edgeoffload": "#00a6a6",
}
NODE_COLORS = {"local": "#7f7f7f", "edge": "#d7191c", "cloud": "#f07c00"}
NODE_LABELS = {"local": "Local", "edge": "Edge", "cloud": "Cloud"}
PROFILE_COLORS = {"small": "#E74C3C", "medium": "#F39C12", "large": "#3498DB"}
DATASET_LABELS = {"lfw": "LFW 正常", "oodface": "OODFace 影像退化", "cplfw": "CPLFW 跨姿態"}


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _num(value: Any, default: float = math.nan) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _mean(values: list[float]) -> float:
    values = [value for value in values if math.isfinite(value)]
    return float(np.mean(values)) if values else math.nan


def _setup_matplotlib() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.sans-serif": ["Microsoft JhengHei", "Microsoft YaHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "figure.dpi": 150,
    })
    return plt


def _save_copy(source: Path, output: Path, name: str) -> Path:
    target = output / name
    shutil.copy2(source, target)
    return target


def _plot_e1_detail(aggregate: list[dict[str, str]], tasks: list[dict[str, str]], output: Path) -> Path:
    plt = _setup_matplotlib()
    e1 = [row for row in aggregate if row["experiment"] == "E1"]
    means = {strategy: _mean([_num(row["mean_latency_ms"]) for row in e1 if row["strategy"] == strategy]) for strategy in STRATEGIES}
    components = {
        "傳輸": {strategy: _mean([_num(row["mean_transfer_ms"]) for row in e1 if row["strategy"] == strategy]) for strategy in STRATEGIES},
        "排隊": {strategy: _mean([_num(row["mean_queue_ms"]) for row in e1 if row["strategy"] == strategy]) for strategy in STRATEGIES},
        "模型推論": {strategy: _mean([_num(row["mean_compute_ms"]) for row in e1 if row["strategy"] == strategy]) for strategy in STRATEGIES},
        "決策": {strategy: _mean([_num(row["mean_decision_ms"]) for row in e1 if row["strategy"] == strategy]) for strategy in STRATEGIES},
    }
    base_components = tuple(components)
    for strategy in STRATEGIES:
        used = sum(components[name][strategy] for name in base_components)
        components.setdefault("其他影像／資料庫處理", {})[strategy] = max(0.0, means[strategy] - used)

    per_group: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in tasks:
        if row["experiment"] == "E1":
            per_group[(row["scenario"], row["strategy"])].append(_num(row["end_to_end_ms"]))
    p95 = {
        strategy: _mean([float(np.percentile(values, 95)) for (scenario, name), values in per_group.items() if name == strategy and values])
        for strategy in STRATEGIES
    }

    fig, axes = plt.subplots(1, 2, figsize=(17, 6), constrained_layout=True)
    x = np.arange(len(STRATEGIES))
    bottom = np.zeros(len(STRATEGIES))
    component_colors = ["#E76F51", "#F4A261", "#2A9D8F", "#457B9D", "#8D99AE"]
    for (name, values), color in zip(components.items(), component_colors):
        heights = np.array([values[strategy] for strategy in STRATEGIES])
        axes[0].bar(x, heights, bottom=bottom, color=color, label=name)
        bottom += heights
    axes[0].set_xticks(x, [STRATEGY_LABELS[strategy] for strategy in STRATEGIES], rotation=28, ha="right")
    axes[0].set_ylabel("平均完成時間（毫秒）")
    axes[0].set_title("E1 完成時間拆解：慢在哪裡？")
    axes[0].legend(fontsize=8, ncol=2)
    axes[0].grid(axis="y", alpha=0.25)

    mean_values = [means[strategy] for strategy in STRATEGIES]
    p95_values = [p95[strategy] for strategy in STRATEGIES]
    width = 0.36
    axes[1].bar(x - width / 2, mean_values, width, label="平均", color="#457B9D")
    axes[1].bar(x + width / 2, p95_values, width, label="P95", color="#E76F51")
    axes[1].set_xticks(x, [STRATEGY_LABELS[strategy] for strategy in STRATEGIES], rotation=28, ha="right")
    axes[1].set_ylabel("完成時間（毫秒）")
    axes[1].set_title("E1 穩定性：平均與 P95")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.25)
    fig.suptitle("E1 正常環境：時間組成與尾端延遲", fontsize=15)
    path = output / "E1_延遲組成與P95.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _plot_e2_scatter(quality: list[dict[str, str]], output: Path) -> Path:
    plt = _setup_matplotlib()
    fig, axis = plt.subplots(figsize=(10, 6), constrained_layout=True)
    markers = {"lfw": "o", "oodface": "s", "cplfw": "^"}
    short_dataset = {"lfw": "LFW", "oodface": "OOD", "cplfw": "CPL"}
    annotation_offsets = {"lfw": (5, 7), "oodface": (5, -15), "cplfw": (5, 7)}
    for dataset in ("lfw", "oodface", "cplfw"):
        subset = [row for row in quality if row["dataset"] == dataset]
        for row in subset:
            x = _num(row["mean_inference_ms"])
            y = _num(row["tar"]) * 100
            profile = row["model_profile"]
            axis.scatter(x, y, s=150, marker=markers[dataset], color=PROFILE_COLORS[profile], edgecolor="black", linewidth=0.6)
            axis.annotate(
                f"{short_dataset[dataset]}-{profile[0].upper()}",
                (x, y),
                xytext=annotation_offsets[dataset],
                textcoords="offset points",
                fontsize=8,
                arrowprops={"arrowstyle": "-", "alpha": 0.25, "linewidth": 0.5},
            )
    for profile, color in PROFILE_COLORS.items():
        axis.scatter([], [], s=100, color=color, label=f"{profile} 模型")
    for dataset, marker in markers.items():
        axis.scatter([], [], s=100, marker=marker, color="#555555", label=DATASET_LABELS[dataset])
    axis.set_xlabel("平均模型推論時間（毫秒，越低越好）")
    axis.set_ylabel("同人接受率 TAR（％，越高越好）")
    axis.set_title("E2 速度與驗證品質：左上角較理想")
    axis.set_ylim(90, 101)
    axis.grid(alpha=0.25)
    axis.legend(ncol=2, fontsize=8)
    path = output / "E2_速度品質散點.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _plot_e2_robustness(quality: list[dict[str, str]], output: Path) -> Path:
    plt = _setup_matplotlib()
    lookup = {(row["dataset"], row["model_profile"]): row for row in quality}
    datasets = ["lfw", "oodface", "cplfw"]
    profiles = ["small", "medium", "large"]
    x = np.arange(len(datasets))
    width = 0.24
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), constrained_layout=True)
    for axis, field, title, ylabel in (
        (axes[0], "tar", "相對 LFW 的 TAR 下降量", "TAR 下降（百分點）"),
        (axes[1], "embedding_success_rate", "相對 LFW 的 embedding 成功率下降量", "成功率下降（百分點）"),
    ):
        for index, profile in enumerate(profiles):
            values = []
            for dataset in datasets:
                normal = _num(lookup.get(("lfw", profile), {}).get(field))
                current = _num(lookup.get((dataset, profile), {}).get(field))
                values.append(max(0.0, (normal - current) * 100))
            bars = axis.bar(x + (index - 1) * width, values, width, label=f"{profile} 模型", color=PROFILE_COLORS[profile])
            for bar, value in zip(bars, values):
                axis.text(bar.get_x() + bar.get_width() / 2, value + 0.1, f"{value:.1f}", ha="center", fontsize=8)
        axis.set_xticks(x, [DATASET_LABELS[dataset] for dataset in datasets])
        axis.set_ylabel(ylabel)
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.25)
    axes[0].legend()
    fig.suptitle("E2 影像條件變差時，模型品質下降多少？", fontsize=15)
    path = output / "E2_品質下降.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _network_coordinates(scenario: str) -> tuple[float, float] | None:
    if not scenario.startswith("network_bw"):
        return None
    try:
        bandwidth = float(scenario.split("network_bw", 1)[1].split("_rtt", 1)[0])
        rtt = float(scenario.split("_rtt", 1)[1])
        return bandwidth, rtt
    except (IndexError, ValueError):
        return None


def _plot_e3_actions(tasks: list[dict[str, str]], output: Path) -> Path:
    plt = _setup_matplotlib()
    from matplotlib.colors import BoundaryNorm, ListedColormap

    network_rows = [row for row in tasks if row["experiment"] == "E3" and _network_coordinates(row["scenario"])]
    bandwidths = sorted({_network_coordinates(row["scenario"])[0] for row in network_rows})
    rtts = sorted({_network_coordinates(row["scenario"])[1] for row in network_rows})
    node_index = {"local": 0, "edge": 1, "cloud": 2}
    cmap = ListedColormap([NODE_COLORS["local"], NODE_COLORS["edge"], NODE_COLORS["cloud"]])
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], cmap.N)
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), constrained_layout=True)
    axes = axes.ravel()
    for axis, strategy in zip(axes, ADAPTIVE):
        matrix = np.full((len(rtts), len(bandwidths)), np.nan)
        shares: dict[tuple[float, float], Counter[str]] = defaultdict(Counter)
        for row in network_rows:
            if row["strategy"] != strategy:
                continue
            bandwidth, rtt = _network_coordinates(row["scenario"])
            shares[(bandwidth, rtt)][row["chosen_node"]] += 1
        for yi, rtt in enumerate(rtts):
            for xi, bandwidth in enumerate(bandwidths):
                counter = shares.get((bandwidth, rtt), Counter())
                if counter:
                    matrix[yi, xi] = node_index[counter.most_common(1)[0][0]]
                    node = counter.most_common(1)[0][0]
                    percent = counter[node] / sum(counter.values()) * 100
                    axis.text(xi, yi, f"{NODE_LABELS[node]}\n{percent:.0f}%", ha="center", va="center", color="white" if node != "local" else "black", fontsize=8)
        axis.imshow(matrix, origin="lower", aspect="auto", cmap=cmap, norm=norm)
        axis.set_title(STRATEGY_LABELS[strategy])
        axis.set_xticks(range(len(bandwidths)), [f"{value:g}" for value in bandwidths])
        axis.set_yticks(range(len(rtts)), [f"{value:g}" for value in rtts])
        axis.set_xlabel("Cloud 頻寬（Mbps）")
        axis.set_ylabel("Cloud RTT（毫秒）")
    axes[-1].axis("off")
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes.tolist(), ticks=[0, 1, 2], label="實際主要選擇端點")
    fig.suptitle("E3 自適應策略的實際節點選擇區域", fontsize=15)
    path = output / "E3_策略動作區域.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _load_scenario_rate(scenario: str) -> tuple[float, float] | None:
    if not scenario.startswith("load_rate"):
        return None
    try:
        rate = float(scenario.split("load_rate", 1)[1].split("_register", 1)[0])
        fraction = float(scenario.split("_register", 1)[1])
        return rate, fraction
    except (IndexError, ValueError):
        return None


def _plot_e4_deadline(aggregate: list[dict[str, str]], output: Path) -> Path:
    plt = _setup_matplotlib()
    rows = [row for row in aggregate if row["experiment"] == "E4" and _load_scenario_rate(row["scenario"])]
    rates = sorted({_load_scenario_rate(row["scenario"])[0] for row in rows})
    fractions = sorted({_load_scenario_rate(row["scenario"])[1] for row in rows})
    strategies = ("rule", "state", "dqn", "ddqn", "smart_edgeoffload")
    fig, axes = plt.subplots(1, len(fractions), figsize=(17, 5), sharey=True, constrained_layout=True)
    for axis, fraction in zip(axes, fractions):
        for strategy in strategies:
            values = []
            for rate in rates:
                matching = [row for row in rows if _load_scenario_rate(row["scenario"]) == (rate, fraction) and row["strategy"] == strategy]
                values.append(_num(matching[0]["deadline_miss_rate"]) * 100 if matching else math.nan)
            axis.plot(rates, values, marker="o", linewidth=2, label=STRATEGY_LABELS[strategy], color=STRATEGY_COLORS[strategy])
        axis.axhline(5, color="#333333", linestyle="--", linewidth=1, label="5% 飽和門檻" if fraction == fractions[0] else None)
        axis.set_title(f"註冊比例 {fraction * 100:.0f}%")
        axis.set_xlabel("同時請求率（次／秒）")
        axis.grid(alpha=0.25)
    axes[0].set_ylabel("Deadline 違約率（%）")
    axes[0].legend(fontsize=7, loc="upper left")
    fig.suptitle("E4 負載增加時，哪個策略先超過 5% 違約率？", fontsize=15)
    path = output / "E4_Deadline違約曲線.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _plot_e5_timeline(tasks: list[dict[str, str]], output: Path) -> Path:
    plt = _setup_matplotlib()
    scenarios = ("s06_cloud_outage_recovery", "s07_edge_cache_recovery")
    strategies = ("cloud", "rule", "dqn", "ddqn", "smart_edgeoffload")
    fig, axes = plt.subplots(2, 2, figsize=(16, 9), constrained_layout=True)
    for row_index, scenario in enumerate(scenarios):
        selected = [row for row in tasks if row["experiment"] == "E5" and row["scenario"] == scenario]
        for col_index, metric in enumerate(("end_to_end_ms", "failure")):
            axis = axes[row_index, col_index]
            for strategy in strategies:
                bins: dict[int, list[float]] = defaultdict(list)
                for item in selected:
                    if item["strategy"] != strategy:
                        continue
                    arrival = _num(item["arrival_ms"])
                    bin_index = int(arrival // 10_000)
                    value = (1.0 - _num(item["success"], 0.0)) * 100 if metric == "failure" else _num(item["end_to_end_ms"])
                    bins[bin_index].append(value)
                xs = sorted(bins)
                ys = [_mean(bins[index]) for index in xs]
                axis.plot([index * 10 for index in xs], ys, marker="o", linewidth=1.6, label=STRATEGY_LABELS[strategy], color=STRATEGY_COLORS[strategy])
            axis.axvspan(70, 150, color="#f4a261", alpha=0.18, label="故障／異常期間")
            if metric == "failure":
                axis.set_ylim(0, max(1.0, axis.get_ylim()[1]))
            axis.set_xlabel("時間（秒）")
            axis.set_ylabel("失敗率（%）" if metric == "failure" else "平均完成時間（毫秒）")
            axis.set_title(("Cloud 中斷" if row_index == 0 else "Edge 暫存恢復") + ("：失敗率" if metric == "failure" else "：完成時間"))
            axis.grid(alpha=0.25)
            if row_index == 0 and col_index == 0:
                axis.legend(fontsize=7, loc="upper left")
    fig.suptitle("E5 故障發生、持續與恢復：策略何時開始反應？", fontsize=15)
    path = output / "E5_故障時間序列.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def curate(source: Path, output: Path) -> Path:
    output.mkdir(parents=True, exist_ok=True)
    plot_dir = output / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    aggregate = _read_csv(source / "scenario_strategy_summary.csv")
    tasks = _read_csv(source / "task_results.csv")
    quality = _read_csv(source / "E2_model_quality.csv")
    source_plots = source / "plots"
    plot_paths = [
        _save_copy(source_plots / "E1_正常基準與決策成本.png", plot_dir, "E1_平均完成時間與決策成本.png"),
        _plot_e1_detail(aggregate, tasks, plot_dir),
        _plot_e2_scatter(quality, plot_dir),
        _plot_e2_robustness(quality, plot_dir),
        _save_copy(source_plots / "E3_策略決策邊界.png", plot_dir, "E3_最佳性能區域.png"),
        _plot_e3_actions(tasks, plot_dir),
        _save_copy(source_plots / "E4_負載擴展熱圖.png", plot_dir, "E4_負載擴展熱圖.png"),
        _plot_e4_deadline(aggregate, plot_dir),
        _save_copy(source_plots / "E5_動態故障與恢復.png", plot_dir, "E5_故障恢復總覽.png"),
        _plot_e5_timeline(tasks, plot_dir),
    ]
    shutil.copy2(source / "E2_model_quality.csv", output / "E2_model_quality.csv")
    shutil.copy2(source / "E4_saturation_threshold.csv", output / "E4_saturation_threshold.csv")
    shutil.copy2(source / "E5_event_window_summary.csv", output / "E5_event_window_summary.csv")
    manifest = {
        "source": str(source),
        "purpose": "兩張主圖／每個實驗的報告版圖表整理",
        "plots": [str(path) for path in plot_paths],
        "note": "既有資料未修改；此資料夾只保存精簡版主圖與必要摘要。",
    }
    (output / "selected_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "README_主圖選擇.md").write_text(
        "# EdgeCloud 五大實驗：精簡主圖\n\n"
        "每個實驗保留兩張主圖，避免同一個研究問題被多張圖重複表達。\n\n"
        "- E1：平均完成時間與決策成本；延遲組成與 P95。\n"
        "- E2：速度—TAR 散點；相對 LFW 的品質下降。\n"
        "- E3：最佳性能區域；自適應策略實際節點選擇區域。\n"
        "- E4：負載擴展熱圖；Deadline 違約曲線與 5% 飽和門檻。\n"
        "- E5：故障恢復總覽；Cloud 中斷與 Edge 暫存恢復的時間序列。\n\n"
        "注意：E3 的最佳性能區域是策略間的結果比較；策略動作區域才是實際 chosen_node 的分布。\n",
        encoding="utf-8",
    )
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description="Curate selected report-ready plots from research_story")
    parser.add_argument("--source", default="experiments_v2/results/research_story")
    parser.add_argument("--output", default="experiments_v2/results/research_story_selected")
    args = parser.parse_args()
    result = curate(Path(args.source), Path(args.output))
    print(f"SELECTED_PLOTS={result}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
