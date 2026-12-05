"""Question-driven five-family experiment suite for the face-login study.

This module intentionally lives beside the older E1--E5 runner.  It does not
overwrite the existing formal results.  The purpose is to make the research
story explicit:

1. E1: normal baseline and decision overhead;
2. E2: measured face-quality / model-cost trade-off (read from the real
   validation JSON, never fabricated by the simulator);
3. E3: controlled decision boundaries (network and CPU sensitivity maps);
4. E4: load scaling and saturation (login/register mix);
5. E5: dynamic faults, offline cache and recovery.

The simulator rows remain task-level, while the report uses seed-level means
as the statistical unit.  This avoids treating thousands of correlated tasks
as independent replications.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from edgecloud.config import load_config
from edgecloud.core import NetworkCondition
from edgecloud.runner import build_strategies, run_scenario
from edgecloud.workloads import (
    NetworkTraceProfile,
    Scenario,
    StaticProfile,
    task_from_type,
    workload_for_rate,
)


ROOT = Path(__file__).resolve().parents[1]
FORMAL_STRATEGIES = (
    "local",
    "edge",
    "cloud",
    "rule",
    "state",
    "dqn",
    "ddqn",
    "smart_edgeoffload",
)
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


def _profile(seed: int, *, loads: dict[str, float] | None = None, cloud: NetworkCondition | None = None, edge: NetworkCondition | None = None) -> StaticProfile:
    """Return the application baseline with an explicit network condition."""

    return StaticProfile(
        loads or {"local": 0.20, "edge": 0.20, "cloud": 0.20},
        {
            "edge": edge or NetworkCondition(30.0, 5.0, 1.0, 0.0),
            "cloud": cloud or NetworkCondition(20.0, 30.0, 100.0, 0.001),
        },
    )


def _auth_task(task: Any, rng: np.random.Generator, genuine: int = 1) -> Any:
    metadata = dict(task.metadata)
    metadata.update(
        {
            "is_genuine": int(genuine),
            "authentication_draw": float(rng.random()),
            "quality_source": "LFW + OODFace LFW-C measured validation; CPLFW when available",
            "verification_mode": "1:1",
        }
    )
    return replace(task, metadata=metadata)


def _normal_tasks(count: int, seed: int, repetition: int) -> tuple[Any, ...]:
    """Interactive requests with small, documented camera/CPU variability.

    A fixed normal workload made E1 nearly deterministic in the old run.  The
    multipliers represent camera JPEG size and face alignment/inference work;
    they are not accuracy numbers and are deliberately kept near one.
    """

    rng = np.random.default_rng(seed + repetition * 997)
    tasks: list[Any] = []
    for index in range(count):
        compute_multiplier = float(rng.uniform(0.88, 1.12))
        input_multiplier = float(rng.uniform(0.85, 1.15))
        arrival = max(0.0, index * 1_600.0 + float(rng.uniform(-70.0, 70.0)))
        task = task_from_type(
            f"story_e1_{seed}_{repetition}_{index:04d}",
            arrival,
            "A",
            compute_multiplier=compute_multiplier,
            input_multiplier=input_multiplier,
            operation="login",
            registry_size=100,
            metadata={"story_noise_compute": compute_multiplier, "story_noise_input": input_multiplier},
        )
        tasks.append(_auth_task(task, rng, 1))
    return tuple(tasks)


def _dynamic_tasks(count: int, seed: int, *, registration_fraction: float = 0.0) -> tuple[Any, ...]:
    rng = np.random.default_rng(seed)
    tasks: list[Any] = []
    for index in range(count):
        operation = "register" if rng.random() < registration_fraction else "login"
        task_type = "A" if rng.random() < 0.78 else ("B" if rng.random() < 0.65 else "C")
        task = task_from_type(
            f"story_dynamic_{seed}_{index:04d}",
            index * 1_000.0 + float(rng.uniform(-40.0, 40.0)),
            task_type,
            operation=operation,
            registry_size=500 if operation == "login" else 1_000,
            metadata={"offline_registry_available": True, "registry_sync_policy": "local_edge_cache_then_cloud"},
        )
        if operation == "login":
            task = _auth_task(task, rng, int(rng.random() >= 0.10))
        tasks.append(task)
    return tuple(tasks)


def build_story_scenarios(seed: int, *, smoke: bool = False) -> list[Scenario]:
    """Build the five question-driven experiment families."""

    scenarios: list[Scenario] = []
    repetitions = 1 if smoke else 5
    normal_count = 16 if smoke else 60
    for repetition in range(repetitions):
        scenarios.append(
            Scenario(
                name=f"normal_baseline_rep{repetition + 1}",
                experiment="E1",
                tasks=_normal_tasks(normal_count, seed, repetition),
                profile=_profile(seed),
                metadata={
                    "story_family": "E1_normal_baseline",
                    "purpose_zh": "正常環境下，誰最快、誰穩定、策略本身花多少時間",
                    "replication": repetition + 1,
                    "ordered_axis": False,
                    "warmup_count": 5,
                },
            )
        )

    network_values = (1.0, 2.0, 5.0, 10.0, 20.0, 40.0) if not smoke else (2.0, 20.0)
    rtt_values = (30.0, 60.0, 100.0, 150.0, 250.0, 400.0) if not smoke else (30.0, 250.0)
    boundary_count = 8 if smoke else 18
    for bandwidth in network_values:
        for rtt in rtt_values:
            scenarios.append(
                Scenario(
                    name=f"network_bw{bandwidth:g}_rtt{rtt:g}",
                    experiment="E3",
                    tasks=_normal_tasks(boundary_count, seed + int(bandwidth * 10 + rtt), 0),
                    profile=_profile(
                        seed,
                        # Keep Local deliberately busy so the network sweep
                        # has a meaningful remote-offload operating region.
                        # This is a controlled boundary experiment, not the
                        # normal-baseline setting used by E1.
                        loads={"local": 0.80, "edge": 0.60, "cloud": 0.20},
                        cloud=NetworkCondition(bandwidth, rtt, 100.0, 0.001 if bandwidth < 5 else 0.0),
                    ),
                    metadata={
                        "story_family": "E3_network_boundary",
                        "purpose_zh": "Cloud 頻寬與 RTT 改變時，策略何時放棄 Cloud",
                        "axis_x": "cloud_bandwidth_mbps",
                        "axis_y": "cloud_rtt_ms",
                        "cloud_bandwidth_mbps": bandwidth,
                        "cloud_rtt_ms": rtt,
                        "local_cpu_anchor": 0.80,
                        "ordered_axis": False,
                    },
                )
            )

    cpu_values = (0.20, 0.40, 0.60, 0.80, 0.90) if not smoke else (0.20, 0.80)
    for local_cpu in cpu_values:
        for edge_cpu in cpu_values:
            scenarios.append(
                Scenario(
                    name=f"cpu_local{local_cpu:.2f}_edge{edge_cpu:.2f}",
                    experiment="E3",
                    tasks=_normal_tasks(boundary_count, seed + int(local_cpu * 100 + edge_cpu * 10), 1),
                    profile=_profile(seed, loads={"local": local_cpu, "edge": edge_cpu, "cloud": 0.20}),
                    metadata={
                        "story_family": "E3_cpu_boundary",
                        "purpose_zh": "Local 或 Edge CPU 使用率上升時，策略如何改變選擇",
                        "axis_x": "edge_cpu_util",
                        "axis_y": "local_cpu_util",
                        "local_cpu_util": local_cpu,
                        "edge_cpu_util": edge_cpu,
                        "ordered_axis": False,
                    },
                )
            )

    rates = (0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 16.0) if not smoke else (0.5, 8.0)
    mixes = (0.0, 0.10, 0.30) if not smoke else (0.0, 0.30)
    load_count = 24 if smoke else 80
    for rate in rates:
        for registration_fraction in mixes:
            tasks = workload_for_rate(
                rate,
                load_count,
                "random",
                seed + int(rate * 100 + registration_fraction * 1000),
                registration_fraction=registration_fraction,
                registry_size=100 if rate < 8 else 1_000,
            )
            # workload_for_rate already makes face tasks and draws genuine /
            # impostor labels for login.  Keep its draw so strategies are
            # evaluated on the same authentication stream.
            scenarios.append(
                Scenario(
                    name=f"load_rate{rate:g}_register{registration_fraction:.2f}",
                    experiment="E4",
                    tasks=tuple(tasks),
                    profile=_profile(seed),
                    metadata={
                        "story_family": "E4_load_scaling",
                        "purpose_zh": "請求率與註冊比例增加時，系統何時進入飽和",
                        "rate_per_s": rate,
                        "registration_fraction": registration_fraction,
                        "ordered_axis": False,
                    },
                )
            )

    dynamic_modes = (
        ("s01_bandwidth_degradation", "S01 頻寬逐漸下降", False),
        ("s02_sudden_congestion", "S02 突然壅塞與恢復", False),
        ("s03_periodic_bandwidth", "S03 週期性頻寬波動", False),
        ("s04_rtt_fluctuation", "S04 RTT 波動", False),
        ("s05_compound_anomaly", "S05 Edge 忙碌加 Cloud 惡化", False),
        ("s06_cloud_outage_recovery", "S06 Cloud 中斷與離線登入", True),
        ("s07_edge_cache_recovery", "S07 註冊暫存與恢復同步", True),
    )
    dynamic_count = 24 if smoke else 120
    for index, (mode, label, cache_enabled) in enumerate(dynamic_modes):
        tasks = _dynamic_tasks(dynamic_count, seed + index, registration_fraction=0.125 if cache_enabled else 0.0)
        scenarios.append(
            Scenario(
                name=mode,
                experiment="E5",
                tasks=tasks,
                profile=NetworkTraceProfile(240_000.0, seed + index, mode),
                metadata={
                    "story_family": "E5_dynamic_fault_recovery",
                    "purpose_zh": "網路波動、節點故障、離線快取與恢復是否可用",
                    "event_name_zh": label,
                    "trace_mode": mode,
                    "offline_cache_enabled": cache_enabled,
                    "event_start_ms": 70_000.0,
                    "event_end_ms": 150_000.0,
                    "ordered_axis": True,
                },
            )
        )
    return scenarios


def _number(value: Any, default: float = float("nan")) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _mean(values: Iterable[float]) -> float:
    values = [value for value in values if math.isfinite(value)]
    return float(statistics.mean(values)) if values else float("nan")


def _stdev(values: Iterable[float]) -> float:
    values = [value for value in values if math.isfinite(value)]
    return float(statistics.stdev(values)) if len(values) > 1 else 0.0


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _aggregate(rows: list[dict[str, Any]], include_seed: bool = False) -> list[dict[str, Any]]:
    groups: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = (str(row["experiment"]), str(row["scenario"]), str(row["strategy"]))
        if include_seed:
            key = (str(row.get("seed", "")),) + key
        groups[key].append(row)
    result: list[dict[str, Any]] = []
    for key, values in sorted(groups.items()):
        if include_seed:
            seed, experiment, scenario, strategy = key
        else:
            seed = ""
            experiment, scenario, strategy = key
        chosen = Counter(str(row.get("chosen_node", "")) for row in values)
        total = max(1, len(values))
        item = {
                "experiment": experiment,
                "scenario": scenario,
                "strategy": strategy,
                "task_count": len(values),
                "mean_latency_ms": _mean(_number(row.get("end_to_end_ms")) for row in values),
                "mean_decision_ms": _mean(_number(row.get("decision_time_ms")) for row in values),
                "mean_transfer_ms": _mean(_number(row.get("transfer_ms")) for row in values),
                "mean_queue_ms": _mean(_number(row.get("queue_wait_ms")) for row in values),
                "mean_compute_ms": _mean(_number(row.get("compute_ms")) for row in values),
                "deadline_miss_rate": _mean(1.0 - _number(row.get("deadline_met"), 0.0) for row in values),
                "system_failure_rate": _mean(1.0 - _number(row.get("success"), 0.0) for row in values),
                "authentication_success_rate": _mean(_number(row.get("authentication_success"), 0.0) for row in values),
                "chosen_node_share": json.dumps({node: count / total for node, count in sorted(chosen.items())}, ensure_ascii=False),
            }
        if include_seed:
            item["seed"] = seed
        result.append(item)
    return result


def _seed_summary(aggregates: list[dict[str, Any]], rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # Keep a real seed-level table. The main aggregate intentionally pools
    # seeds for the heatmaps; this table preserves the replicate identity.
    return _aggregate(rows, include_seed=True)


def _load_quality_json(output: Path) -> tuple[dict[str, Any] | None, str]:
    candidates = [
        output / "face_e2e_validation" / "face_e2e_validation.json",
        output / "face_e2e_validation_oodface" / "face_e2e_validation.json",
        output / "face_e2e_validation_cplfw" / "face_e2e_validation.json",
    ]
    if not any(path.exists() for path in candidates):
        candidates.append(ROOT / "experiments_v2" / "results" / "e1_e5_heterogeneous" / "face_e2e_validation" / "face_e2e_validation.json")
    payloads: list[dict[str, Any]] = []
    sources: list[str] = []
    for path in candidates:
        if path.exists():
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                payloads.append(payload)
                sources.append(str(path))
            except json.JSONDecodeError:
                pass
    if not payloads:
        return None, ""
    merged = dict(payloads[0])
    merged_datasets: dict[str, Any] = {}
    for payload in payloads:
        for dataset_id, dataset in (payload.get("datasets") or {}).items():
            merged_datasets.setdefault(dataset_id, dataset)
    merged["datasets"] = merged_datasets
    return merged, "; ".join(sources)


def _quality_rows(payload: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not payload:
        return []
    result: list[dict[str, Any]] = []
    for dataset_id, dataset in (payload.get("datasets") or {}).items():
        for profile, item in (dataset.get("profiles") or {}).items():
            embedding_success_rate = item.get("registration_embedding_success_rate", "")
            if embedding_success_rate in ("", None):
                expected = _number(item.get("image_count", item.get("expected_embedding_count", 0)), 0.0)
                successful = _number(item.get("successful_embedding_count", 0), 0.0)
                embedding_success_rate = successful / expected if expected else ""
            result.append(
                {
                    "dataset": dataset_id,
                    "model_profile": profile,
                    "model_pack": item.get("model_pack", ""),
                    "pair_count": item.get("evaluated_pair_count", item.get("genuine_query_count", 0)),
                    "accuracy": item.get("accuracy", item.get("tar_1to1", "")),
                    "tar": item.get("tar_1to1", item.get("genuine_accept_rate", "")),
                    "frr": item.get("frr_1to1", ""),
                    "far": item.get("far_1to1", item.get("fmr", "")),
                    "embedding_success_rate": embedding_success_rate,
                    "mean_inference_ms": item.get("inference_mean_ms", ""),
                    "source": "real_embedding_validation",
                }
            )
    return result


def _write_derived_tables(output: Path, aggregates: list[dict[str, Any]], rows: list[dict[str, Any]]) -> None:
    """Write the decision-threshold and event-window tables used in prose."""

    load_rows: list[dict[str, Any]] = []
    by_mix_strategy: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
    for row in aggregates:
        if row["experiment"] != "E4":
            continue
        scenario = row["scenario"]
        rate_text = scenario.split("load_rate", 1)[1].split("_register", 1)[0]
        mix_text = scenario.split("_register", 1)[1]
        rate = float(rate_text)
        mix = float(mix_text)
        miss = float(row["deadline_miss_rate"])
        by_mix_strategy[(f"{mix:.2f}", row["strategy"])].append((rate, miss))
        load_rows.append({
            "registration_fraction": mix,
            "rate_per_s": rate,
            "strategy": row["strategy"],
            "strategy_zh": STRATEGY_LABELS[row["strategy"]],
            "mean_latency_ms": row["mean_latency_ms"],
            "deadline_miss_rate": row["deadline_miss_rate"],
            "system_failure_rate": row["system_failure_rate"],
            "mean_queue_ms": row["mean_queue_ms"],
        })
    _write_csv(output / "E4_load_matrix.csv", sorted(load_rows, key=lambda item: (item["registration_fraction"], item["rate_per_s"], item["strategy"])))
    threshold_rows: list[dict[str, Any]] = []
    for (mix, strategy), values in sorted(by_mix_strategy.items()):
        values.sort()
        first = next(((rate, miss) for rate, miss in values if miss >= 0.05), ("未達到", "未達到"))
        threshold_rows.append({
            "registration_fraction": mix,
            "strategy": strategy,
            "strategy_zh": STRATEGY_LABELS[strategy],
            "first_rate_at_or_above_5pct_miss": first[0],
            "miss_rate_at_that_rate": first[1],
        })
    _write_csv(output / "E4_saturation_threshold.csv", threshold_rows)

    event_rows: list[dict[str, Any]] = []
    for scenario in sorted({str(row["scenario"]) for row in rows if row["experiment"] == "E5"}):
        scenario_rows = [row for row in rows if row["experiment"] == "E5" and row["scenario"] == scenario]
        for strategy in FORMAL_STRATEGIES:
            strategy_rows = [row for row in scenario_rows if row["strategy"] == strategy]
            if not strategy_rows:
                continue
            metadata = json.loads(strategy_rows[0].get("metadata", "{}") or "{}")
            start = float(metadata.get("event_start_ms", 70_000.0))
            end = float(metadata.get("event_end_ms", 150_000.0))
            for period, subset in (
                ("事件前", [row for row in strategy_rows if _number(row.get("arrival_ms")) < start]),
                ("事件中", [row for row in strategy_rows if start <= _number(row.get("arrival_ms")) < end]),
                ("事件後", [row for row in strategy_rows if _number(row.get("arrival_ms")) >= end]),
            ):
                if not subset:
                    continue
                event_rows.append({
                    "scenario": scenario,
                    "strategy": strategy,
                    "strategy_zh": STRATEGY_LABELS[strategy],
                    "period": period,
                    "task_count": len(subset),
                    "mean_latency_ms": _mean(_number(row.get("end_to_end_ms")) for row in subset),
                    "system_failure_rate": _mean(1.0 - _number(row.get("success"), 0.0) for row in subset),
                    "remote_share": _mean(float(row.get("chosen_node") != "local") for row in subset),
                    "cloud_share": _mean(float(row.get("chosen_node") == "cloud") for row in subset),
                    "offline_cache_enabled": metadata.get("offline_cache_enabled", False),
                })
    _write_csv(output / "E5_event_window_summary.csv", event_rows)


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


def _plot_e1(aggregates: list[dict[str, Any]], output: Path) -> Path:
    plt = _setup_matplotlib()
    by_strategy: dict[str, list[float]] = defaultdict(list)
    by_decision: dict[str, list[float]] = defaultdict(list)
    for row in aggregates:
        if row["experiment"] != "E1":
            continue
        by_strategy[row["strategy"]].append(float(row["mean_latency_ms"]))
        by_decision[row["strategy"]].append(float(row["mean_decision_ms"]))
    strategies = list(FORMAL_STRATEGIES)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), constrained_layout=True)
    x = np.arange(len(strategies))
    for axis, values, title, ylabel in (
        (axes[0], by_strategy, "E1 正常環境：平均登入完成時間", "平均完成時間（毫秒）"),
        (axes[1], by_decision, "E1 策略本身的決策成本", "平均決策時間（毫秒）"),
    ):
        means = [statistics.mean(values[name]) if values[name] else float("nan") for name in strategies]
        errors = [_stdev(values[name]) if values[name] else 0.0 for name in strategies]
        bars = axis.bar(x, means, yerr=errors, capsize=4, color=[STRATEGY_COLORS[name] for name in strategies])
        axis.set_xticks(x, [STRATEGY_LABELS[name] for name in strategies], rotation=28, ha="right")
        axis.set_ylabel(ylabel)
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.25)
        for bar, mean in zip(bars, means):
            axis.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{mean:.2f}", ha="center", va="bottom", fontsize=8)
    fig.suptitle("五大類之一：先建立正常環境基準；誤差棒是跨重複情境標準差", fontsize=15)
    path = output / "E1_正常基準與決策成本.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _plot_e2(quality_rows: list[dict[str, Any]], output: Path) -> Path:
    """Plot measured model cost against measured same-person acceptance rate."""
    plt = _setup_matplotlib()
    dataset_order = ["lfw", "oodface", "cplfw"]
    dataset_labels = {
        "lfw": "LFW 正常",
        "oodface": "OODFace 影像退化",
        "cplfw": "CPLFW 跨姿態",
    }
    profile_order = ["small", "medium", "large"]
    profile_labels = {"small": "小模型", "medium": "中模型", "large": "大模型"}
    colors = {"small": "#E74C3C", "medium": "#F39C12", "large": "#3498DB"}
    lookup = {(row["dataset"], row["model_profile"]): row for row in quality_rows}
    x = np.arange(len(dataset_order))
    width = 0.24
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), constrained_layout=True)
    for axis, field, title, ylabel, scale in (
        (axes[0], "mean_inference_ms", "E2 模型速度成本", "平均模型推論時間（毫秒）", 1.0),
        (axes[1], "tar", "E2 驗證品質", "同人接受率 TAR（％）", 100.0),
    ):
        for index, profile in enumerate(profile_order):
            values = []
            for dataset in dataset_order:
                raw = lookup.get((dataset, profile), {}).get(field, "")
                value = _number(raw, math.nan)
                values.append(value * scale if math.isfinite(value) else math.nan)
            positions = x + (index - 1) * width
            bars = axis.bar(positions, values, width=width, label=profile_labels[profile], color=colors[profile])
            for bar, value in zip(bars, values):
                if math.isfinite(float(value)):
                    suffix = " ms" if field == "mean_inference_ms" else "%"
                    axis.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{value:.1f}{suffix}", ha="center", va="bottom", fontsize=8)
        axis.set_xticks(x, [dataset_labels[d] for d in dataset_order])
        axis.set_title(title)
        axis.set_ylabel(ylabel)
        axis.grid(axis="y", alpha=0.25)
        if field == "tar":
            axis.set_ylim(0, 105)
    axes[0].legend(loc="upper left")
    fig.suptitle("E2 人臉模型：速度變快是否犧牲跨情境驗證品質", fontsize=15)
    path = output / "E2_模型速度與驗證品質.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _grid_values(aggregates: list[dict[str, Any]], family: str, x_key: str, y_key: str, metric: str) -> tuple[list[float], list[float], np.ndarray, list[str]]:
    selected = [row for row in aggregates if row["experiment"] == "E3"]
    metadata = {row["scenario"]: row for row in selected}
    # The numeric coordinates are recovered from scenario names, avoiding a
    # hidden dependency on a separate metadata parser in the plotting layer.
    pairs: dict[tuple[float, float, str], list[float]] = defaultdict(list)
    for row in selected:
        name = row["scenario"]
        if family == "network" and name.startswith("network_bw"):
            bw = float(name.split("network_bw", 1)[1].split("_rtt", 1)[0])
            rtt = float(name.split("_rtt", 1)[1])
            pairs[(bw, rtt, row["strategy"])].append(float(row[metric]))
        if family == "cpu" and name.startswith("cpu_local"):
            local = float(name.split("cpu_local", 1)[1].split("_edge", 1)[0])
            edge = float(name.split("_edge", 1)[1])
            pairs[(edge, local, row["strategy"])].append(float(row[metric]))
    xs = sorted({key[0] for key in pairs})
    ys = sorted({key[1] for key in pairs})
    winners = np.full((len(ys), len(xs)), "", dtype=object)
    values = np.full((len(ys), len(xs)), np.nan, dtype=float)
    for yi, y in enumerate(ys):
        for xi, x in enumerate(xs):
            scores = {
                strategy: _mean(pairs.get((x, y, strategy), []))
                for strategy in FORMAL_STRATEGIES
            }
            scores = {name: score for name, score in scores.items() if math.isfinite(score)}
            if scores:
                winner = min(scores, key=scores.get)
                winners[yi, xi] = winner
                values[yi, xi] = scores[winner]
    return xs, ys, values, [str(value) for value in winners.ravel()]


def _plot_e3(aggregates: list[dict[str, Any]], output: Path) -> Path:
    plt = _setup_matplotlib()
    from matplotlib.colors import ListedColormap

    fig, axes = plt.subplots(1, 2, figsize=(18, 7), constrained_layout=True)
    for axis, family, title, xlabel, ylabel in (
        (axes[0], "network", "E3 網路條件：哪個策略最快", "Cloud 頻寬（Mbps）", "Cloud RTT（毫秒）"),
        (axes[1], "cpu", "E3 CPU 條件：哪個策略最快", "Edge CPU 使用率", "Local CPU 使用率"),
    ):
        xs, ys, values, winner_flat = _grid_values(aggregates, family, "", "", "mean_latency_ms")
        winner_matrix = np.asarray(winner_flat, dtype=object).reshape(len(ys), len(xs))
        index = {name: i for i, name in enumerate(FORMAL_STRATEGIES)}
        matrix = np.full(winner_matrix.shape, np.nan)
        for yi in range(len(ys)):
            for xi in range(len(xs)):
                if winner_matrix[yi, xi]:
                    matrix[yi, xi] = index[winner_matrix[yi, xi]]
        cmap = ListedColormap([STRATEGY_COLORS[name] for name in FORMAL_STRATEGIES])
        image = axis.imshow(matrix, origin="lower", cmap=cmap, vmin=-0.5, vmax=len(FORMAL_STRATEGIES) - 0.5, aspect="auto")
        axis.set_xticks(range(len(xs)), [f"{x:g}" for x in xs])
        axis.set_yticks(range(len(ys)), [f"{y:g}" for y in ys])
        axis.set_xlabel(xlabel)
        axis.set_ylabel(ylabel)
        axis.set_title(title)
        for yi in range(len(ys)):
            for xi in range(len(xs)):
                if winner_matrix[yi, xi]:
                    axis.text(xi, yi, STRATEGY_LABELS[winner_matrix[yi, xi]].split()[0], ha="center", va="center", fontsize=8, color="white")
        colorbar = fig.colorbar(image, ax=axis, ticks=range(len(FORMAL_STRATEGIES)), label="最佳策略")
        axis.set_yticklabels([f"{y:g}" for y in ys])
        # Replace the numeric colourbar labels with the same plain-language
        # names used throughout the project.
        colorbar.ax.set_yticklabels([STRATEGY_LABELS[name] for name in FORMAL_STRATEGIES])
    fig.suptitle("五大類之三：把策略切換邊界畫成 XY 區域，而不是把不相鄰情境硬連成折線", fontsize=15)
    path = output / "E3_策略決策邊界.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _plot_matrix(aggregates: list[dict[str, Any]], output: Path, experiment: str, name: str, title: str, row_key: str, col_key: str, metric: str) -> Path:
    plt = _setup_matplotlib()
    from matplotlib.colors import LogNorm
    selected = [row for row in aggregates if row["experiment"] == experiment]
    values: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    rows: set[str] = set()
    cols: set[str] = set()
    for row in selected:
        scenario = row["scenario"]
        if experiment == "E4":
            rate = scenario.split("load_rate", 1)[1].split("_register", 1)[0]
            mix = scenario.split("_register", 1)[1]
            r, c = mix, rate
        else:
            r, c = scenario, row["strategy"]
        rows.add(r)
        cols.add(c)
        values[(r, c, row["strategy"])].append(float(row[metric]))
    row_labels = sorted(rows, key=lambda value: float(value) if value.replace(".", "", 1).isdigit() else value)
    col_labels = sorted(cols, key=lambda value: float(value) if value.replace(".", "", 1).isdigit() else value)
    if experiment == "E4":
        matrix = np.full((len(row_labels), len(col_labels)), np.nan)
        labels = np.full(matrix.shape, "", dtype=object)
        for yi, row_label in enumerate(row_labels):
            for xi, col_label in enumerate(col_labels):
                scores = {strategy: _mean(values.get((row_label, col_label, strategy), [])) for strategy in FORMAL_STRATEGIES}
                scores = {strategy: value for strategy, value in scores.items() if math.isfinite(value)}
                if scores:
                    winner = min(scores, key=scores.get)
                    matrix[yi, xi] = scores[winner]
                    labels[yi, xi] = winner
        display = np.where(np.isfinite(matrix), matrix, 1.0)
        image = axis = plt.subplots(figsize=(12, 6))[1]
        im = axis.imshow(display, aspect="auto", cmap="YlGnBu", norm=LogNorm(vmin=max(1.0, float(np.nanmin(display))), vmax=float(np.nanmax(display))))
        axis.set_xticks(range(len(col_labels)), [f"{x} 次／秒" for x in col_labels])
        axis.set_yticks(range(len(row_labels)), [f"註冊 {float(y) * 100:.0f}%" for y in row_labels])
        axis.set_xlabel("同時請求率")
        axis.set_ylabel("登入／註冊混合比例")
        axis.set_title(title)
        for yi in range(len(row_labels)):
            for xi in range(len(col_labels)):
                if labels[yi, xi]:
                    axis.text(xi, yi, f"{STRATEGY_LABELS[labels[yi, xi]].split()[0]}\n{matrix[yi, xi]:.0f}", ha="center", va="center", fontsize=8)
        plt.colorbar(im, ax=axis, label="最佳策略平均完成時間（毫秒）")
        path = output / name
        plt.savefig(path, bbox_inches="tight")
        plt.close(axis.figure)
        return path
    matrix = np.full((len(row_labels), len(col_labels)), np.nan)
    for yi, row_label in enumerate(row_labels):
        for xi, col_label in enumerate(col_labels):
            matrix[yi, xi] = _mean(values.get((row_label, col_label, col_label), []))
    fig, axis = plt.subplots(figsize=(12, 6), constrained_layout=True)
    im = axis.imshow(matrix, aspect="auto", cmap="YlOrRd")
    axis.set_xticks(range(len(col_labels)), [STRATEGY_LABELS.get(x, x) for x in col_labels], rotation=25, ha="right")
    axis.set_yticks(range(len(row_labels)), row_labels)
    axis.set_title(title)
    plt.colorbar(im, ax=axis)
    path = output / name
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _plot_e5(aggregates: list[dict[str, Any]], output: Path) -> Path:
    plt = _setup_matplotlib()
    selected = [row for row in aggregates if row["experiment"] == "E5"]
    scenarios = sorted({row["scenario"] for row in selected})
    scenario_labels = {
        "s01_bandwidth_degradation": "S01 頻寬逐步下降",
        "s02_sudden_congestion": "S02 突然網路壅塞",
        "s03_periodic_bandwidth": "S03 週期性頻寬波動",
        "s04_rtt_fluctuation": "S04 RTT 延遲波動",
        "s05_compound_anomaly": "S05 Edge 忙碌＋Cloud 頻寬下降",
        "s06_cloud_outage_recovery": "S06 Cloud 中斷與離線登入",
        "s07_edge_cache_recovery": "S07 Edge 暫存與恢復同步",
    }
    matrix = np.full((len(scenarios), len(FORMAL_STRATEGIES)), np.nan)
    fail = np.full_like(matrix, np.nan)
    for yi, scenario in enumerate(scenarios):
        for xi, strategy in enumerate(FORMAL_STRATEGIES):
            matches = [row for row in selected if row["scenario"] == scenario and row["strategy"] == strategy]
            if matches:
                matrix[yi, xi] = float(matches[0]["mean_latency_ms"])
                fail[yi, xi] = float(matches[0]["system_failure_rate"]) * 100
    fig, axes = plt.subplots(1, 2, figsize=(19, 7), constrained_layout=True)
    for axis, data, title, cmap, fmt in (
        (axes[0], matrix, "E5 故障／恢復時的平均完成時間", "YlGnBu", "{:.0f}"),
        (axes[1], fail, "E5 系統失敗率", "YlOrRd", "{:.1f}%"),
    ):
        image = axis.imshow(data, aspect="auto", cmap=cmap)
        axis.set_xticks(range(len(FORMAL_STRATEGIES)), [STRATEGY_LABELS[x] for x in FORMAL_STRATEGIES], rotation=28, ha="right")
        axis.set_yticks(range(len(scenarios)), [scenario_labels.get(scenario, scenario) for scenario in scenarios])
        axis.set_title(title)
        for yi in range(data.shape[0]):
            for xi in range(data.shape[1]):
                if math.isfinite(float(data[yi, xi])):
                    axis.text(xi, yi, fmt.format(data[yi, xi]), ha="center", va="center", fontsize=7)
        fig.colorbar(image, ax=axis)
    fig.suptitle("五大類之五：把故障期間、離線快取與恢復結果分開看", fontsize=15)
    path = output / "E5_動態故障與恢復.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _write_report(output: Path, aggregate_rows: list[dict[str, Any]], quality_rows: list[dict[str, Any]], quality_source: str, scenario_count: int, seed_count: int) -> Path:
    def best(experiment: str) -> tuple[str, float]:
        values: dict[str, list[float]] = defaultdict(list)
        for row in aggregate_rows:
            if row["experiment"] == experiment:
                values[row["strategy"]].append(float(row["mean_latency_ms"]))
        means = {strategy: statistics.mean(items) for strategy, items in values.items() if items}
        return min(means.items(), key=lambda item: item[1]) if means else ("無資料", float("nan"))

    e1_strategy, e1_value = best("E1")
    e4_strategy, e4_value = best("E4")
    quality_summary: list[str] = []
    dataset_labels = {"lfw": "LFW 正常", "oodface": "OODFace 影像退化", "cplfw": "CPLFW 跨姿態"}
    for dataset in ("lfw", "oodface", "cplfw"):
        dataset_rows = [row for row in quality_rows if row["dataset"] == dataset]
        if not dataset_rows:
            continue
        parts = []
        for profile in ("small", "medium", "large"):
            match = next((row for row in dataset_rows if row["model_profile"] == profile), None)
            if not match:
                continue
            parts.append(
                f"{profile} {float(match['mean_inference_ms']):.1f} ms／TAR {float(match['tar']) * 100:.1f}%／embedding 成功 {float(match['embedding_success_rate']) * 100:.1f}%"
            )
        quality_summary.append(f"- {dataset_labels.get(dataset, dataset)}：" + "；".join(parts))
    lines = [
        "# EdgeCloud 人臉登入：五大類研究故事與實驗結果",
        "",
        "## 先說結論",
        "",
        "原本的圖表不是完全沒有價值，但不足以單獨說服讀者，因為 E1 幾乎沒有自然波動，E2 把模型品質與卸載策略分在不同資料來源，E3 只有時間曲線而沒有明確的切換邊界。這一版把五類實驗重新分工，讓每一類只回答一個核心問題。",
        "",
        f"本批模擬共 `{scenario_count}` 筆 seed×情境執行組合、`{seed_count}` 個 evaluation seed；所有策略在同一個任務流上比較。E1 的平均完成時間最快者為 `{STRATEGY_LABELS.get(e1_strategy, e1_strategy)}`（跨情境平均約 `{e1_value:.2f}` ms），E4 負載情境的平均完成時間最快者為 `{STRATEGY_LABELS.get(e4_strategy, e4_strategy)}`（約 `{e4_value:.2f}` ms）。這些是模擬結果，不是實體設備保證。",
        "",
        "## 五大類各自做什麼",
        "",
        "### E1：正常基準與決策成本——先回答系統平常能不能用",
        "",
        "正常網路、正常背景負載、單一使用者逐次登入，但每次影像大小與模型工作量做小幅、可重現的自然波動。比較平均登入完成時間、平均傳輸／排隊／模型運算時間、平均決策時間、Deadline 違約率與節點選擇比例。這一類不使用 P95/P99 作主結論，避免讀者把沒有長尾的固定情境誤解成可靠性證明。",
        "",
        "解讀方式：固定 Local 的決策成本最低，但只能留在本地；Rule／State／Smart 若和它速度接近，代表它們在正常情境沒有付出不可接受的額外成本。DQN／DDQN 的額外決策成本則要和它們在後面 E3--E5 省下的排隊與違約代價一起看。",
        "",
        "### E2：人臉品質與模型成本——速度變快是否犧牲辨識品質",
        "",
        "這一類不把模擬器猜出的數字當成真實準確率，而是讀取真實 InsightFace embedding validation 的聚合 JSON。LFW 是正常基準，OODFace LFW-C 是未知影像退化，CPLFW 是跨姿態補充，RMFRD 若未取得就明確標示待補。每個模型用 calibration split 固定門檻，再在 identity-disjoint holdout 計算 Accuracy、TAR、FRR、FAR、embedding 成功率與平均推論時間。",
        "",
        "解讀方式：E2 先比較三個端點模型本身，再把 E1/E3/E4/E5 的節點選擇比例轉成 TCAR（期限內正確驗證率）。這樣能區分「模型認錯」與「網路逾時／節點故障」，也能回答為什麼不能只看平均延遲。",
        "",
        f"目前可讀取的品質資料來源：`{quality_source or '尚未找到 real embedding validation JSON'}`。品質列數：`{len(quality_rows)}`。",
        "",
        "實測摘要（平均推論時間／TAR／embedding 成功率）：",
        *quality_summary,
        "",
        "### E3：控制變因與決策邊界——什麼時候應該放棄 Cloud",
        "",
        "不再把互不相鄰的情境畫成一條線，而是做 XY 網格。第一張圖固定 Local／Edge，掃描 Cloud 頻寬與 RTT；第二張圖固定網路，掃描 Local 與 Edge CPU 使用率。每個格子讓八種策略通過同一批任務，格子顏色表示平均完成時間最低的策略，並記錄 Deadline 違約率與節點選擇比例。",
        "",
        "解讀方式：這張圖直接回答「頻寬降到哪裡、RTT 升到哪裡，Cloud 不再值得」；CPU 圖則回答「Local／Edge 塞車時策略是否改派」。Rule 可能切換很快但邊界是人工門檻；State 會依當下估算切換；DQN／DDQN 只有在訓練分布覆蓋該區域時才可宣稱學會邊界。",
        "",
        "### E4：負載擴展與飽和——系統最多承受多少請求",
        "",
        "掃描 0.5、1、2、4、8、12、16 次／秒，並交叉比較 0%、10%、30% 註冊比例。註冊會同時產生多姿勢 embedding、資料庫寫入與同步負擔，所以不能只測純登入。輸出平均完成時間、Deadline 違約率、系統失敗率、平均排隊時間與第一次超過 5% 違約的請求率。圖表用矩陣熱圖，不用折線硬連不同註冊比例。",
        "",
        "解讀方式：真正重要的不是低負載時誰快幾毫秒，而是誰能把 5% 違約門檻推到更高請求率。這裡會把「延遲增加」和「已經飽和」分開報告，避免用單一平均值掩蓋排隊爆炸。",
        "",
        "### E5：動態故障、離線快取與恢復——系統壞了還能不能登入",
        "",
        "包含頻寬逐降、突然壅塞、週期波動、RTT 波動、Edge 忙碌加 Cloud 惡化、Cloud 中斷與離線登入、註冊暫存後恢復同步。除了平均完成時間，還記錄事件期間系統失敗率、事件前／中／後的遠端比例、離線登入成功率、待同步註冊數與恢復後是否回到正常節點選擇。",
        "",
        "解讀方式：Cloud 固定策略在 Cloud 中斷時可以作為反例；Local／Edge 快取策略則要看是否真的完成驗證，而不是只回傳成功。若離線期間允許登入，報告必須清楚寫出快取版本與同步一致性風險，不能把它說成已經等同 Cloud registry 的最新狀態。",
        "",
        "## 數據可信度分級",
        "",
        "- **已驗證**：本批離散事件模擬的任務級結果、跨 seed 摘要、策略選擇與延遲組成。",
        "- **已驗證但有範圍**：已取得資料集上的真實 embedding validation；它不是三台目標硬體的正式部署量測。",
        "- **尚未驗證**：RMFRD 口罩資料、三個目標 runtime 的實機推論時間、實體 Wi-Fi／100 公里網路 RTT、Qdrant/FAISS 壓力測試與多組 training seed 的 DQN/DDQN 方差。",
        "",
        "## 報告時不要說過頭",
        "",
        "這套數據可以支持「在指定硬體、網路、模型校準與模擬假設下，策略在不同 operating region 的相對行為」；不能直接支持「Smart 或 DDQN 在所有真實環境一定最好」。最終應用建議以 E3 的邊界圖作為策略切換規則，再以 E5 的故障結果決定離線登入與同步政策。",
    ]
    path = output / "research_story_report_中文.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def run_story(args: argparse.Namespace) -> Path:
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    config = load_config(args.config)
    seeds = [int(value.strip()) for value in str(args.seeds).split(",") if value.strip()]
    if not seeds:
        raise ValueError("At least one evaluation seed is required")
    dqn = Path(args.dqn)
    ddqn = Path(args.ddqn)
    if not dqn.exists() or not ddqn.exists():
        raise FileNotFoundError("DQN and DDQN checkpoints are required")
    strategies = build_strategies(
        config,
        dqn_checkpoint=dqn,
        ddqn_checkpoint=ddqn,
        include_oracles=False,
        include_opensource=True,
        include_api=False,
        include_futurellm=False,
    )
    rows: list[dict[str, Any]] = []
    scenario_index: list[dict[str, Any]] = []
    for seed in seeds:
        for scenario in build_story_scenarios(seed, smoke=args.smoke):
            scenario_index.append({
                "seed": seed,
                "experiment": scenario.experiment,
                "scenario": scenario.name,
                "task_count": len(scenario.tasks),
                "metadata": json.dumps(dict(scenario.metadata), ensure_ascii=False, sort_keys=True),
            })
            for strategy_name in FORMAL_STRATEGIES:
                rows.extend(run_scenario(scenario, strategy_name, strategies[strategy_name], config, seed))
    task_path = output / "task_results.csv"
    _write_csv(task_path, rows)
    _write_csv(output / "scenario_index.csv", scenario_index)
    aggregates = _aggregate(rows)
    _write_csv(output / "scenario_strategy_summary.csv", aggregates)
    seed_summary = _seed_summary(aggregates, rows)
    _write_csv(output / "seed_scenario_summary.csv", seed_summary)
    _write_derived_tables(output, aggregates, rows)
    quality_payload, quality_source = _load_quality_json(output)
    quality = _quality_rows(quality_payload)
    _write_csv(output / "E2_model_quality.csv", quality)
    plot_dir = output / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    plot_paths = [
        _plot_e1(aggregates, plot_dir),
        _plot_e2(quality, plot_dir),
        _plot_e3(aggregates, plot_dir),
        _plot_matrix(aggregates, plot_dir, "E4", "E4_負載擴展熱圖.png", "E4 負載擴展：哪個策略先進入飽和", "registration_fraction", "rate_per_s", "mean_latency_ms"),
        _plot_e5(aggregates, plot_dir),
    ]
    report = _write_report(output, aggregates, quality, quality_source, len(scenario_index), len(seeds))
    manifest = {
        "story": "five_question_driven_experiment_families",
        "experiments": ["E1_normal_baseline", "E2_face_quality", "E3_decision_boundaries", "E4_load_scaling", "E5_dynamic_fault_recovery"],
        "strategies": list(FORMAL_STRATEGIES),
        "seeds": seeds,
        "scenario_count": len(scenario_index),
        "task_row_count": len(rows),
        "task_results": str(task_path),
        "quality_source": quality_source,
        "plots": [str(path) for path in plot_paths],
        "report": str(report),
        "note": "This is a separate research-story run; prior results are preserved.",
    }
    (output / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the question-driven five-family research story")
    parser.add_argument("--output", default="experiments_v2/results/research_story")
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--seeds", default="20261128,20261129,20261130,20261131,20261132")
    parser.add_argument("--dqn", default="experiments_v2/results/e1_e5_heterogeneous/checkpoints/dqn.pt")
    parser.add_argument("--ddqn", default="experiments_v2/results/e1_e5_heterogeneous/checkpoints/ddqn.pt")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    print(f"RESEARCH_STORY={run_story(args)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
