"""Plots that expose uncertainty instead of hiding it in a single mean."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from .redesigned_plots import STRATEGY_COLORS, STRATEGY_LABELS, _close, _setup_matplotlib
from .research_reporting import bootstrap_ci, per_seed_statistics


FOCUS = ("cloud", "rule", "state", "ddqn", "smart_edgeoffload")
EXPERIMENTS = ("E1", "E2", "E3", "E4", "E5")


def _read_rows(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def plot_research_suite(task_csv: str | Path, output_dir: str | Path) -> list[Path]:
    rows = _read_rows(task_csv)
    per_seed = per_seed_statistics(rows)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    plt = _setup_matplotlib()
    paths: list[Path] = []

    fig, axes = plt.subplots(2, 1, figsize=(19, 12), constrained_layout=True)
    x = np.arange(len(EXPERIMENTS), dtype=float)
    width = 0.14
    for axis, metric, title, scale in (
        (axes[0], "mean_latency_ms", "跨 evaluation seed 的平均延遲與 95% 信賴區間", "毫秒"),
        (axes[1], "deadline_miss_rate", "跨 evaluation seed 的 Deadline 違約率與 95% 信賴區間", "%"),
    ):
        for index, strategy in enumerate(FOCUS):
            values: list[float] = []
            lows: list[float] = []
            highs: list[float] = []
            for experiment in EXPERIMENTS:
                sample = [
                    float(item[metric])
                    for item in per_seed
                    if item["experiment"] == experiment and item["strategy"] == strategy and np.isfinite(float(item[metric]))
                ]
                mean = float(np.mean(sample)) if sample else float("nan")
                low, high = bootstrap_ci(sample, seed=index + len(experiment))
                values.append(mean * (100.0 if metric == "deadline_miss_rate" else 1.0))
                lows.append((mean - low) * (100.0 if metric == "deadline_miss_rate" else 1.0))
                highs.append((high - mean) * (100.0 if metric == "deadline_miss_rate" else 1.0))
            axis.bar(
                x + (index - (len(FOCUS) - 1) / 2) * width,
                values,
                width,
                yerr=np.vstack([lows, highs]),
                capsize=3,
                label=STRATEGY_LABELS.get(strategy, strategy),
                color=STRATEGY_COLORS.get(strategy, "#666666"),
            )
        axis.set_xticks(x, [f"{name}" for name in EXPERIMENTS])
        axis.set_ylabel(scale)
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.25)
        if metric == "mean_latency_ms":
            axis.set_yscale("symlog", linthresh=100.0)
    axes[0].legend(ncol=5, fontsize=9)
    fig.suptitle("研究可信度：不同 evaluation seed 的結果穩定性", fontsize=16)
    paths.append(_close(fig, output / "07_跨Seed95信賴區間.png"))

    manifest = {
        "figure_count": len(paths),
        "figures": [path.name for path in paths],
        "focus_strategies": list(FOCUS),
        "semantics": "Error bars are 95% bootstrap confidence intervals over seed-level metrics; no task-level pseudo-replication is used.",
    }
    (output / "research_plot_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return paths
