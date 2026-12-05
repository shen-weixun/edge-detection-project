"""Reader-oriented plots for the measured E2 face-quality validation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _configure_chinese_font():
    import matplotlib as mpl

    mpl.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Microsoft JhengHei", "Microsoft YaHei"]
    mpl.rcParams["axes.unicode_minus"] = False
    mpl.rcParams["font.size"] = 15
    mpl.rcParams["axes.labelsize"] = 17
    mpl.rcParams["xtick.labelsize"] = 15
    mpl.rcParams["ytick.labelsize"] = 15
    mpl.rcParams["legend.fontsize"] = 14


def plot_quality_suite(input_json: str | Path, output_dir: str | Path) -> list[Path]:
    import matplotlib.pyplot as plt

    _configure_chinese_font()
    result = json.loads(Path(input_json).read_text(encoding="utf-8"))
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    datasets = result["datasets"]
    profiles = ["small", "medium", "large"]
    profile_labels = {"small": "Local small model", "medium": "Edge medium model", "large": "Cloud large model"}
    profile_tick_labels = {"small": "Local small\nmodel", "medium": "Edge medium\nmodel", "large": "Cloud large\nmodel"}
    colors = {"small": "#e74c3c", "medium": "#f39c12", "large": "#3498db"}

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), constrained_layout=True)
    dataset_ids = list(datasets)
    x = np.arange(len(dataset_ids))
    width = 0.28
    group_spacing = 0.35
    for index, profile in enumerate(profiles):
        values = [float(datasets[dataset]["profiles"][profile]["inference_mean_ms"]) for dataset in dataset_ids]
        positions = x + (index - 1) * group_spacing
        axes[0].bar(positions, values, width, label=profile_labels[profile], color=colors[profile])
        for xpos, value in zip(positions, values):
            axes[0].text(xpos, value, f"{value:.0f}", ha="center", va="bottom", fontsize=14, rotation=0)
        coverage = []
        for dataset in dataset_ids:
            item = datasets[dataset]["profiles"][profile]
            if "image_count" in item:
                coverage.append(float(item["successful_embedding_count"]) / max(1, item["image_count"]))
            else:
                coverage.append(float(item.get("registration_embedding_success_rate", 0.0)))
        axes[1].bar(positions, np.asarray(coverage) * 100.0, width, label=profile_labels[profile], color=colors[profile])
        for xpos, value in zip(positions, np.asarray(coverage) * 100.0):
            axes[1].text(xpos, value, f"{value:.0f}%", ha="center", va="bottom", fontsize=14, rotation=0)
    axes[0].set_ylabel("Inference time\n(ms; lower is better)", fontsize=17)
    dataset_labels = {
        "lfw": "LFW normal",
        "oodface": "OODFace\nLFW-C",
        "cplfw": "CPLFW\ncross-pose",
        "rmfrd": "RMFRD masked",
    }
    labels = [dataset_labels.get(dataset, dataset) for dataset in dataset_ids]
    axes[0].set_xticks(x, labels)
    axes[0].tick_params(axis="both", labelsize=15)
    axes[0].legend(fontsize=14, loc="lower left", bbox_to_anchor=(0.0, 1.02), borderaxespad=0.0)
    axes[1].set_ylabel("Successful embedding\nrate (%)", fontsize=17)
    axes[1].set_ylim(0, 105)
    axes[1].set_xticks(x, labels)
    axes[1].tick_params(axis="both", labelsize=15)
    cost_path = output / "E2_模型成本與影像可用率.png"
    fig.savefig(cost_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    oodface = datasets.get("oodface")
    if not oodface:
        return [cost_path]
    conditions = sorted({condition for item in oodface["profiles"].values() for condition in item.get("conditions", {})})
    matrix = np.zeros((len(conditions), len(profiles)), dtype=float)
    for row, condition in enumerate(conditions):
        for col, profile in enumerate(profiles):
            matrix[row, col] = float(oodface["profiles"][profile].get("conditions", {}).get(condition, {}).get("frr_1to1", np.nan)) * 100.0
    fig, ax = plt.subplots(figsize=(10, max(5, len(conditions) * 0.23)), constrained_layout=True)
    cmap = plt.get_cmap("YlOrRd").copy()
    cmap.set_bad("#d9d9d9")
    image = ax.imshow(np.ma.masked_invalid(matrix), cmap=cmap, vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(profiles)), [profile_tick_labels[profile] for profile in profiles])
    ax.set_yticks(range(len(conditions)), conditions, fontsize=10)
    ax.set_xlabel("Deployed endpoint\nmodel", fontsize=17)
    ax.set_ylabel("OODFace-style\ncorruption", fontsize=17)
    ax.tick_params(axis="both", labelsize=14)
    for row in range(len(conditions)):
        for col in range(len(profiles)):
            value = matrix[row, col]
            label = f"{value:.0f}%" if np.isfinite(value) else "No valid pairs"
            ax.text(col, row, label, ha="center", va="center", fontsize=14)
    colorbar = fig.colorbar(image, ax=ax)
    colorbar.set_label("FRR (%)", fontsize=16)
    colorbar.ax.tick_params(labelsize=14)
    frr_path = output / "E2_OODFace各情境拒絕率.png"
    fig.savefig(frr_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return [cost_path, frr_path]


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot measured E2 dataset quality")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    for path in plot_quality_suite(args.input, args.output):
        print(f"E2_PLOT={path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
