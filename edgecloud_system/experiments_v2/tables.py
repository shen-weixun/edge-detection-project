"""Materialize analysis tables from task-level experiment results."""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from edgecloud.analysis import read_rows


METRIC_FIELDS = [
    "n",
    "mean_latency_ms",
    "p50_latency_ms",
    "p95_latency_ms",
    "p99_latency_ms",
    "mean_decision_time_ms",
    "deadline_miss_rate",
    "success_rate",
    "mean_reward",
    "mean_regret_ms",
    "latency_std_ms",
]


def _number(row: dict[str, Any], field: str, default: float = float("nan")) -> float:
    try:
        return float(row.get(field, default))
    except (TypeError, ValueError):
        return default


def _summarize_grouped(rows: list[dict[str, Any]], keys: list[str]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[tuple(str(row.get(key, "")) for key in keys)].append(row)

    result: list[dict[str, Any]] = []
    for group_key, group in sorted(groups.items()):
        latency = np.asarray([_number(row, "end_to_end_ms") for row in group], dtype=float)
        finite_latency = latency[np.isfinite(latency)]
        decision = np.asarray([_number(row, "decision_time_ms") for row in group], dtype=float)
        reward = np.asarray([_number(row, "reward") for row in group], dtype=float)
        miss = np.asarray([1.0 - _number(row, "deadline_met") for row in group], dtype=float)
        success = np.asarray([_number(row, "success") for row in group], dtype=float)
        face_logins = [row for row in group if row.get("application") == "face" and row.get("operation") == "login"]
        genuine = np.asarray([_number(row, "is_genuine") for row in face_logins], dtype=float)
        accepted = np.asarray([_number(row, "authentication_accepted") for row in face_logins], dtype=float)
        finite_completion = [
            _number(row, "arrival_ms") + _number(row, "end_to_end_ms")
            for row in group
            if np.isfinite(_number(row, "end_to_end_ms"))
        ]
        span_ms = max(finite_completion) - min(_number(row, "arrival_ms") for row in group) if finite_completion else float("nan")
        impostor_mask = genuine == 0
        genuine_mask = genuine == 1
        regrets = np.asarray(
            [
                _number(row, "regret_ms")
                for row in group
                if str(row.get("regret_ms", "")) not in {"", "nan", "None"}
            ],
            dtype=float,
        )
        values = {
            "n": len(group),
            "mean_latency_ms": float(np.mean(finite_latency)) if len(finite_latency) else float("nan"),
            "p50_latency_ms": float(np.percentile(finite_latency, 50)) if len(finite_latency) else float("nan"),
            "p95_latency_ms": float(np.percentile(finite_latency, 95)) if len(finite_latency) else float("nan"),
            "p99_latency_ms": float(np.percentile(finite_latency, 99)) if len(finite_latency) else float("nan"),
            "mean_decision_time_ms": float(np.nanmean(decision)),
            "deadline_miss_rate": float(np.nanmean(miss)),
            "success_rate": float(np.nanmean(success)),
            "completion_rate": float(np.nanmean(success)),
            "throughput_tasks_per_s": float(np.sum(success) / (span_ms / 1_000.0)) if span_ms and span_ms > 0 else float("nan"),
            "authentication_failure_rate": float(1.0 - np.mean([_number(row, "authentication_success") for row in group])),
            "far": float(np.mean(accepted[impostor_mask])) if np.any(impostor_mask) else float("nan"),
            "fnmr": float(1.0 - np.mean(accepted[genuine_mask])) if np.any(genuine_mask) else float("nan"),
            "result_consistency_rate": float(np.mean([_number(row, "result_consistent", 1.0) for row in group])),
            "mean_reward": float(np.nanmean(reward)),
            "mean_regret_ms": float(np.nanmean(regrets)) if len(regrets) else float("nan"),
            "latency_std_ms": float(np.std(finite_latency, ddof=1)) if len(finite_latency) > 1 else 0.0,
        }
        result.append({**dict(zip(keys, group_key)), **values})
    return result


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: Iterable[str] | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    fields = list(fieldnames or (rows[0].keys() if rows else []))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _format(value: Any) -> str:
    if isinstance(value, float):
        if math.isnan(value):
            return ""
        return f"{value:.4f}"
    return str(value)


def _write_markdown(path: Path, rows: list[dict[str, Any]], title: str) -> Path:
    fields = list(rows[0].keys()) if rows else []
    lines = [f"# {title}", ""]
    if not fields:
        lines.append("No rows.")
    else:
        lines.append("| " + " | ".join(fields) + " |")
        lines.append("|" + "|".join("---" for _ in fields) + "|")
        for row in rows:
            lines.append("| " + " | ".join(_format(row.get(field, "")) for field in fields) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _best_by_experiment(summary_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in summary_rows:
        grouped[str(row["experiment"])].append(row)
    result = []
    for experiment, rows in sorted(grouped.items()):
        latency = sorted(rows, key=lambda row: (float(row["mean_latency_ms"]), str(row["strategy"])))
        miss = sorted(rows, key=lambda row: (float(row["deadline_miss_rate"]), str(row["strategy"])))
        result.append(
            {
                "experiment": experiment,
                "best_latency_strategy": latency[0]["strategy"],
                "best_mean_latency_ms": float(latency[0]["mean_latency_ms"]),
                "best_deadline_strategy": miss[0]["strategy"],
                "best_deadline_miss_rate": float(miss[0]["deadline_miss_rate"]),
            }
        )
    return result


def write_tables(task_csv: str | Path, summary_csv: str | Path, output_dir: str | Path) -> list[Path]:
    """Write CSV and Markdown tables used by the report and later analysis."""
    rows = read_rows(task_csv)
    summary_rows = read_rows(summary_csv)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    written.append(_write_csv(output / "summary_by_experiment_strategy.csv", summary_rows))
    scenario_rows = _summarize_grouped(rows, ["experiment", "scenario", "strategy"])
    strategy_rows = _summarize_grouped(rows, ["strategy"])
    experiment_rows = _summarize_grouped(rows, ["experiment"])
    best_rows = _best_by_experiment(summary_rows)
    written.extend(
        [
            _write_csv(output / "scenario_summary.csv", scenario_rows),
            _write_csv(output / "strategy_overall.csv", strategy_rows),
            _write_csv(output / "experiment_overall.csv", experiment_rows),
            _write_csv(output / "best_strategy_by_experiment.csv", best_rows),
        ]
    )

    experiments = sorted({str(row["experiment"]) for row in summary_rows})
    for experiment in experiments:
        experiment_rows = [row for row in summary_rows if str(row["experiment"]) == experiment]
        written.append(_write_csv(output / f"{experiment}_summary.csv", experiment_rows))

    written.append(
        _write_markdown(
            output / "summary_by_experiment_strategy.md",
            summary_rows,
            "Summary by Experiment and Strategy",
        )
    )
    written.append(
        _write_markdown(
            output / "best_strategy_by_experiment.md",
            best_rows,
            "Best Strategy by Experiment",
        )
    )
    (output / "README.md").write_text(
        "# Generated Tables\n\n"
        "These tables are generated from `task_results.csv`. The per-experiment strategy table is the primary comparison table; the other tables provide scenario, strategy-overall, experiment-overall and best-observed views.\n",
        encoding="utf-8",
    )
    written.append(output / "README.md")
    return written
