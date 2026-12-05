"""Research-hardening reports for multi-seed and face-authentication evidence.

The simulator already emits task-level authentication fields and the project
already contains a real InsightFace/LFW calibration file.  This module turns
those two sources into auditable research outputs: per-seed summaries,
bootstrap confidence intervals, face-specific metrics, and a frozen-training
protocol record.
"""

from __future__ import annotations

import csv
import hashlib
import json
import platform
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np


METRICS = (
    ("mean_latency_ms", "平均延遲（毫秒）"),
    ("p95_latency_ms", "P95 延遲（毫秒）"),
    ("deadline_miss_rate", "Deadline 違約率"),
    ("decision_time_ms", "決策時間（毫秒）"),
    ("system_failure_rate", "系統失敗率"),
    ("authentication_failure_rate", "辨識失敗率"),
    ("far", "FAR"),
    ("fnmr", "FNMR"),
)


def _float(value: Any, default: float = float("nan")) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number


def _mean(values: Iterable[float]) -> float:
    data = np.asarray([value for value in values if np.isfinite(value)], dtype=float)
    return float(np.mean(data)) if len(data) else float("nan")


def _p95(values: Iterable[float]) -> float:
    data = np.asarray([value for value in values if np.isfinite(value)], dtype=float)
    return float(np.percentile(data, 95)) if len(data) else float("nan")


def bootstrap_ci(values: Iterable[float], seed: int = 0, samples: int = 2_000) -> tuple[float, float]:
    data = np.asarray([value for value in values if np.isfinite(value)], dtype=float)
    if len(data) == 0:
        return float("nan"), float("nan")
    if len(data) == 1:
        return float(data[0]), float(data[0])
    rng = np.random.default_rng(seed)
    boot = rng.choice(data, size=(samples, len(data)), replace=True).mean(axis=1)
    return float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def _group(rows: list[dict[str, Any]], *keys: str) -> dict[tuple[str, ...], list[dict[str, Any]]]:
    grouped: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(str(row.get(key, "")) for key in keys)].append(row)
    return grouped


def _metric_values(group: list[dict[str, Any]]) -> dict[str, float]:
    latencies = [_float(row.get("end_to_end_ms")) for row in group]
    login_rows = [row for row in group if row.get("operation") == "login"]
    genuine = np.asarray([_float(row.get("is_genuine"), 0.0) for row in login_rows], dtype=float)
    accepted = np.asarray([_float(row.get("authentication_accepted"), 0.0) for row in login_rows], dtype=float)
    genuine_mask = genuine == 1
    impostor_mask = genuine == 0
    return {
        "mean_latency_ms": _mean(latencies),
        "p95_latency_ms": _p95(latencies),
        "deadline_miss_rate": _mean([1.0 - _float(row.get("deadline_met"), 0.0) for row in group]),
        "decision_time_ms": _mean([_float(row.get("decision_time_ms")) for row in group]),
        "system_failure_rate": _mean([1.0 - _float(row.get("success"), 0.0) for row in group]),
        "authentication_failure_rate": _mean([1.0 - _float(row.get("authentication_success"), 0.0) for row in group]),
        "far": float(np.mean(accepted[impostor_mask])) if np.any(impostor_mask) else float("nan"),
        "fnmr": float(1.0 - np.mean(accepted[genuine_mask])) if np.any(genuine_mask) else float("nan"),
    }


def per_seed_statistics(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return one comparable observation per experiment/strategy/seed."""

    result: list[dict[str, Any]] = []
    for (experiment, strategy, seed), group in sorted(_group(rows, "experiment", "strategy", "seed").items()):
        item: dict[str, Any] = {
            "experiment": experiment,
            "strategy": strategy,
            "seed": int(seed) if seed.isdigit() else seed,
            "task_count": len(group),
        }
        item.update(_metric_values(group))
        result.append(item)
    return result


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys()) if rows else []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


def write_seed_statistics(rows: list[dict[str, Any]], output_dir: str | Path) -> dict[str, Path]:
    """Write per-seed data and 95% CIs computed across seeds."""

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    per_seed = per_seed_statistics(rows)
    per_seed_path = _write_csv(output / "per_seed_summary.csv", per_seed)

    aggregate: list[dict[str, Any]] = []
    for (experiment, strategy), group in sorted(_group(per_seed, "experiment", "strategy").items()):
        item: dict[str, Any] = {
            "experiment": experiment,
            "strategy": strategy,
            "seed_count": len(group),
        }
        for metric, _label in METRICS:
            values = [_float(row.get(metric)) for row in group]
            finite = [value for value in values if np.isfinite(value)]
            stable_seed = sum(ord(char) for char in f"{experiment}|{strategy}|{metric}") & 0xFFFF
            low, high = bootstrap_ci(finite, seed=stable_seed)
            item[f"{metric}_mean"] = _mean(finite)
            item[f"{metric}_std_between_seeds"] = float(np.std(finite, ddof=1)) if len(finite) > 1 else 0.0
            item[f"{metric}_ci95_low"] = low
            item[f"{metric}_ci95_high"] = high
        aggregate.append(item)
    aggregate_path = _write_csv(output / "confidence_intervals.csv", aggregate)

    seed_values = sorted({str(item["seed"]) for item in per_seed})
    lines = [
        "# 跨 Seed 研究統計報告",
        "",
        f"本報告以 {len(seed_values)} 個 evaluation seed 計算每個實驗／策略的平均值、跨 seed 標準差與 95% bootstrap 信賴區間。使用的 seed：{', '.join(seed_values)}。",
        "",
        "## 解讀原則",
        "",
        "- 每個 seed 先在相同情境結構下完成整批任務，再把 seed-level 指標視為統計觀測值。",
        "- 主要結論應報告平均值與 95% 信賴區間，不只報單一 seed 的平均值。",
        "- 本批固定同一組已訓練 checkpoint，改變 evaluation seed；因此這是環境／任務隨機性的穩健性，不等同於不同神經網路初始化的 training variance。",
        "",
        "## 主要輸出",
        "",
        "- `per_seed_summary.csv`：每個 experiment／strategy／seed 的原始統計觀測。",
        "- `confidence_intervals.csv`：跨 seed 平均、標準差與 95% 信賴區間。",
        "- 若要研究訓練初始化差異，需另外以多組 training seed 產生 checkpoint，再做 checkpoint-level 比較。",
    ]
    report_path = output / "研究統計報告_中文.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"per_seed": per_seed_path, "confidence_intervals": aggregate_path, "report": report_path}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_training_protocol(
    config: dict[str, Any],
    dqn_checkpoint: str | Path,
    ddqn_checkpoint: str | Path,
    output_path: str | Path,
) -> Path:
    """Record how frozen DQN/DDQN checkpoints relate to evaluation."""

    checkpoints = {"DQN": Path(dqn_checkpoint), "DDQN": Path(ddqn_checkpoint)}
    training = config.get("training", {})
    lines = [
        "# DQN／DDQN 訓練與測試紀錄",
        "",
        "本正式批次在測試期間凍結 DQN／DDQN，不進行 gradient update。兩者使用相同 observation、action、workload factory、episode 數與 reward；差異只在 DQN／DDQN target value 的計算方式。",
        "",
        "## 訓練參數",
        "",
        f"- episodes：`{training.get('episodes', 'unknown')}`",
        f"- 每 episode 任務數：`{training.get('tasks_per_episode', 'unknown')}`",
        f"- replay buffer：`{training.get('replay_capacity', 'unknown')}`",
        f"- batch size：`{training.get('batch_size', 'unknown')}`",
        f"- learning rate：`{training.get('learning_rate', 'unknown')}`",
        f"- gamma：`{training.get('gamma', 'unknown')}`",
        f"- training seed：`{training.get('seed', 'unknown')}`",
        "",
        "## Frozen checkpoint",
        "",
        "| 演算法 | 檔案 | SHA-256 前 16 碼 | episode 數 | reward 首／末 10 集平均 |",
        "|---|---|---|---:|---:|",
    ]
    for label, path in checkpoints.items():
        history = path.parent / "training_history.json"
        checksum = _sha256(path)[:16] if path.exists() else "missing"
        history_text = "未找到"
        episode_count = "-"
        reward_text = "-"
        if history.exists():
            try:
                payload = json.loads(history.read_text(encoding="utf-8"))
                values = [float(value) for value in payload.get(label.lower(), [])]
                episode_count = str(len(values))
                if values:
                    first = float(np.mean(values[:10]))
                    last = float(np.mean(values[-10:]))
                    reward_text = f"{first:.3f}／{last:.3f}"
                history_text = str(history)
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                history_text = "格式無法讀取"
        lines.append(f"| {label} | `{path}` | `{checksum}` | {episode_count} | {reward_text} |")
    lines += [
        "",
        "## 研究限制",
        "",
        "本紀錄證明測試使用 frozen checkpoint，但本批跨 seed 結果只改變 evaluation seed；尚未把不同神經網路初始化的 training seed 當成主要統計單位。若要主張訓練穩定性，應另外訓練多組 checkpoint。",
    ]
    path = Path(output_path)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_face_validation_report(
    rows: list[dict[str, Any]],
    benchmark_path: str | Path,
    output_path: str | Path,
) -> Path:
    """Summarize measured model quality separately from system failures."""

    benchmark = json.loads(Path(benchmark_path).read_text(encoding="utf-8"))
    profiles = benchmark.get("profiles", {})
    face_rows = [row for row in rows if row.get("application") == "face"]
    login_rows = [row for row in face_rows if row.get("operation") == "login"]
    register_rows = [row for row in face_rows if row.get("operation") == "register"]
    strategy_groups = _group(login_rows, "strategy")
    lines = [
        "# 人臉 1:1 驗證與 1:N 補充報告",
        "",
        "本報告把「模型辨識錯誤」與「系統執行失敗」分開。E2 的主要評估是 1:1 verification；1:N Top-1 只作補充。正式 simulator 使用凍結的 InsightFace／LFW 校準，真實 LFW 與 OODFace LFW-C 的條件分組結果另存於 face_e2e_validation 報告；這能避免把網路 timeout 誤算成臉部辨識錯誤。",
        "",
        "## 真實模型校準摘要",
        "",
        "| 模型 profile | Model pack | TAR | FMR | FNMR | 1:N Top-1 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for name, profile in profiles.items():
        lines.append(
            f"| {name} | {profile.get('model_pack', '')} | {float(profile.get('tar', float('nan'))):.3f} | "
            f"{float(profile.get('fmr', float('nan'))):.3f} | {float(profile.get('fnmr', float('nan'))):.3f} | "
            f"{float(profile.get('identification_top1', float('nan'))):.3f} |"
        )
    lines += [
        "",
        "## 策略層級登入結果",
        "",
        "| 策略 | 登入任務數 | FAR | FNMR | 系統失敗率 | 辨識／系統合併失敗率 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for strategy_key, group in sorted(strategy_groups.items()):
        strategy = strategy_key[0] if isinstance(strategy_key, tuple) else strategy_key
        metrics = _metric_values(group)
        lines.append(
            f"| {strategy} | {len(group)} | {metrics['far']:.3f} | {metrics['fnmr']:.3f} | "
            f"{metrics['system_failure_rate']:.3f} | {metrics['authentication_failure_rate']:.3f} |"
        )
    register_success = _mean([_float(row.get("success"), 0.0) for row in register_rows])
    lines += [
        "",
        "## 註冊結果",
        "",
        f"本批註冊任務數：`{len(register_rows)}`；註冊系統完成率：`{register_success:.3f}`。註冊流程的五姿勢與 replica 同步仍需在真實相機／Qdrant 部署上做端到端壓力測試。",
        "",
        "## 尚未宣稱的內容",
        "",
        "- LFW 校準不是正式手機相機、liveness 或目標 Cloud 硬體的保證。",
        "- simulator 中的 authentication draw 是依據量測 TAR／FMR 的隨機化模型，不是每一筆任務重新跑一次原始影像。",
        "- 正式部署仍應在三個目標端點重新量測模型、網路、向量資料庫與 liveness。",
    ]
    path = Path(output_path)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_calibration_provenance(benchmark_path: str | Path, output_path: str | Path) -> Path:
    """Materialize an auditable copy of the calibration provenance."""

    benchmark = json.loads(Path(benchmark_path).read_text(encoding="utf-8"))
    payload = {
        "benchmark_path": str(Path(benchmark_path).resolve()),
        "dataset": benchmark.get("dataset", {}),
        "profiles": benchmark.get("profiles", {}),
        "notes": benchmark.get("notes", []),
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
        },
        "interpretation": "Profiles are real InsightFace/LFW calibration values; endpoint placement and network conditions remain simulator controls unless separately measured.",
    }
    path = Path(output_path)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
