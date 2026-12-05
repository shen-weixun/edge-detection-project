"""Result aggregation, confidence intervals, and report materialization."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Any, Iterable

import numpy as np


def read_rows(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _float(values: Iterable[Any]) -> list[float]:
    return [float(value) for value in values]


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["experiment"], row["strategy"])].append(row)
    summaries: list[dict[str, Any]] = []
    for (experiment, strategy), group in sorted(grouped.items()):
        latencies = np.asarray(_float(row["end_to_end_ms"] for row in group), dtype=float)
        finite_latencies = latencies[np.isfinite(latencies)]
        decisions = np.asarray(_float(row["decision_time_ms"] for row in group), dtype=float)
        rewards = np.asarray(_float(row["reward"] for row in group), dtype=float)
        misses = np.asarray([1.0 - float(row["deadline_met"]) for row in group], dtype=float)
        success = np.asarray([float(row["success"]) for row in group], dtype=float)
        face_logins = [row for row in group if row.get("application") == "face" and row.get("operation") == "login"]
        genuine = np.asarray([float(row.get("is_genuine", 0)) for row in face_logins], dtype=float)
        accepted = np.asarray([float(row.get("authentication_accepted", 0)) for row in face_logins], dtype=float)
        auth_success = np.asarray([float(row.get("authentication_success", 0)) for row in group], dtype=float)
        impostor_mask = genuine == 0
        genuine_mask = genuine == 1
        regrets = np.asarray(
            [float(row["regret_ms"]) for row in group if row.get("regret_ms") not in {None, "", "nan"}],
            dtype=float,
        )
        summaries.append(
            {
                "experiment": experiment,
                "strategy": strategy,
                "n": len(group),
                "mean_latency_ms": float(np.mean(finite_latencies)) if len(finite_latencies) else float("nan"),
                "p50_latency_ms": float(np.percentile(finite_latencies, 50)) if len(finite_latencies) else float("nan"),
                "p95_latency_ms": float(np.percentile(finite_latencies, 95)) if len(finite_latencies) else float("nan"),
                "p99_latency_ms": float(np.percentile(finite_latencies, 99)) if len(finite_latencies) else float("nan"),
                "mean_decision_time_ms": float(np.mean(decisions)),
                "deadline_miss_rate": float(np.mean(misses)),
                "success_rate": float(np.mean(success)),
                "completion_rate": float(np.mean(success)),
                "authentication_failure_rate": float(1.0 - np.mean(auth_success)) if len(auth_success) else float("nan"),
                "far": float(np.mean(accepted[impostor_mask])) if np.any(impostor_mask) else float("nan"),
                "fnmr": float(1.0 - np.mean(accepted[genuine_mask])) if np.any(genuine_mask) else float("nan"),
                "result_consistency_rate": float(np.mean([float(row.get("result_consistent", 1)) for row in group])),
                "mean_reward": float(np.mean(rewards)),
                "mean_regret_ms": float(np.mean(regrets)) if len(regrets) else float("nan"),
                "latency_std_ms": float(np.std(finite_latencies, ddof=1)) if len(finite_latencies) > 1 else 0.0,
            }
        )
    return summaries


def bootstrap_mean_ci(values: Iterable[float], seed: int = 0, samples: int = 2_000) -> tuple[float, float]:
    data = np.asarray(list(values), dtype=float)
    if len(data) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    bootstrap = rng.choice(data, size=(samples, len(data)), replace=True).mean(axis=1)
    return float(np.percentile(bootstrap, 2.5)), float(np.percentile(bootstrap, 97.5))


def write_summary(rows: list[dict[str, Any]], output_path: str | Path) -> Path:
    summaries = summarize(rows)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = list(summaries[0].keys()) if summaries else []
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summaries)
    return path


def applicability_regions(summaries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Produce data for a decision-mechanism applicability map.

    The first version uses observed mean latency + deadline miss rate; it does
    not invent a winner when data is missing. The plotting layer can render
    this as a scatter/heatmap.
    """
    result = []
    for item in summaries:
        result.append(
            {
                "experiment": item["experiment"],
                "strategy": item["strategy"],
                "latency_ms": item["mean_latency_ms"],
                "deadline_miss_rate": item["deadline_miss_rate"],
                "decision_time_ms": item["mean_decision_time_ms"],
            }
        )
    return result


def write_markdown_report(
    result_csv: str | Path,
    summary_csv: str | Path,
    output_path: str | Path,
) -> Path:
    rows = read_rows(result_csv)
    summaries = summarize(rows)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# EdgeCloud Offloading Experiment Report",
        "",
        "This report is generated from frozen-test task-level results.",
        "",
        "## Summary",
        "",
        "| Experiment | Strategy | Mean (ms) | P50 (ms) | P95 (ms) | P99 (ms) | Deadline miss | Completion | FAR | FNMR | Regret (ms) | Decision (ms) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in summaries:
        lines.append(
            f"| {item['experiment']} | {item['strategy']} | {item['mean_latency_ms']:.2f} | "
            f"{item['p50_latency_ms']:.2f} | {item['p95_latency_ms']:.2f} | {item['p99_latency_ms']:.2f} | "
            f"{item['deadline_miss_rate']:.3f} | {item['completion_rate']:.3f} | "
            f"{item['far']:.3f} | {item['fnmr']:.3f} | {item['mean_regret_ms']:.2f} | "
            f"{item['mean_decision_time_ms']:.2f} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation guardrails",
            "",
            "- DQN and DDQN results are valid only when the checkpoint manifest shows training completed before evaluation.",
            "- API results must report backend/model/latency and should not be treated as deterministic unless the mock backend was used.",
            "- The simulator uses synthetic tasks calibrated by future face-recognition benchmarks; it is not a measurement of a real camera pipeline.",
            "- Oracle rows are analytical reference points, not deployable strategies.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path

