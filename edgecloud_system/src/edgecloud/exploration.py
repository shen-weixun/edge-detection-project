"""Large, auditable parameter sweeps for exploratory experiment mining.

This module intentionally produces many small, self-describing experiments
instead of one opaque aggregate run. Every case stores its parameters,
purpose, raw task rows, strategy summaries, and a short machine-generated
interpretation. It is for hypothesis discovery; formal claims still require
pre-registered seeds and calibration data.
"""

from __future__ import annotations

import copy
import csv
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np

from .config import load_config, node_configs
from .core import EnvironmentProfile, NetworkCondition, ObservationPerturbation, OffloadingSimulator, Task
from .opensource import OPEN_SOURCE_REFERENCES
from .runner import build_strategies, run_scenario
from .strategies import MockLlamaClient, LlamaApiStrategy
from .workloads import (
    DEFAULT_NODES,
    Scenario,
    StaticProfile,
    TraceProfile,
    task_from_type,
    workload_for_rate,
)


@dataclass(frozen=True)
class SweepCase:
    case_id: str
    family: str
    purpose: str
    parameters: dict[str, Any]
    scenario: Scenario


FAMILY_PURPOSES = {
    "e1_grid": "搜尋 CPU、頻寬、RTT、任務大小交互下，Rule/State/DQN/DDQN/API 的決策切換邊界。",
    "capacity_scaling": "改變三個節點的相對運算能力，檢查 CPU utilization 與實際 capacity 是否產生反直覺結果。",
    "e2_load_phase": "掃描 arrival rate、任務順序與運算量，尋找 queue saturation 和 deadline miss 的相變區域。",
    "e3_trace": "比較 periodic、ramp、burst、random walk 在不同請求速率下的適應與恢復。",
    "e4_observation": "掃描 state age、measurement error、missing fields 的組合，找出 robustness 崩潰邊界。",
    "e5_api_break_even": "掃描 compute multiplier、payload size 和 API decision latency，尋找 API 的淨收益 break-even。",
    "boundary_random": "使用固定 seed 的 Latin-hypercube-like random samples，挖掘尚未手工列出的多因素衝突。",
}


def _task_sequence(task_type: str, count: int, arrival_ms: float, multiplier: float = 1.0, input_multiplier: float = 1.0) -> tuple[Task, ...]:
    return tuple(
        task_from_type(
            f"sweep_{task_type}_{index:04d}",
            index * arrival_ms,
            task_type,
            compute_multiplier=multiplier,
            input_multiplier=input_multiplier,
        )
        for index in range(count)
    )


def _scenario(case_id: str, family: str, tasks: tuple[Task, ...], profile: EnvironmentProfile, parameters: dict[str, Any], perturbation: Optional[ObservationPerturbation] = None) -> Scenario:
    return Scenario(
        name=case_id,
        experiment="SWEEP",
        tasks=tasks,
        profile=profile,
        perturbation=perturbation or ObservationPerturbation(),
        metadata={"case_id": case_id, "family": family, **parameters},
    )


def generate_cases(seed: int = 20261129, random_samples: int = 100) -> list[SweepCase]:
    cases: list[SweepCase] = []
    index = 1

    def add(family: str, purpose: str, parameters: dict[str, Any], scenario: Scenario) -> None:
        nonlocal index
        cases.append(SweepCase(f"SW{index:05d}", family, purpose, parameters, scenario))
        index += 1

    # 1) Controlled E1 decision-boundary grid.
    for task_type in ("A", "C"):
        for local_load in (0.10, 0.50, 0.80):
            for edge_bw in (5.0, 20.0, 80.0):
                for cloud_rtt in (40.0, 80.0, 200.0):
                    params = {
                        "task_type": task_type,
                        "local_load": local_load,
                        "edge_bandwidth_mbps": edge_bw,
                        "edge_rtt_ms": 20.0,
                        "cloud_bandwidth_mbps": 100.0,
                        "cloud_rtt_ms": cloud_rtt,
                    }
                    profile = StaticProfile(
                        {"local": local_load, "edge": 0.35, "cloud": 0.15},
                        {
                            "edge": NetworkCondition(edge_bw, 20.0),
                            "cloud": NetworkCondition(100.0, cloud_rtt),
                        },
                    )
                    add(
                        "e1_grid",
                        FAMILY_PURPOSES["e1_grid"],
                        params,
                        _scenario(f"SW{index:05d}", "e1_grid", _task_sequence(task_type, 1, 1.0), profile, params),
                    )

    # 2) Relative capacity scaling. These are controlled ratios, not claims
    # about a particular CPU/GPU.
    for local_scale in (0.5, 1.0, 2.0):
        for edge_scale in (0.5, 1.0, 2.0):
            for cloud_scale in (0.5, 1.0, 2.0):
                params = {"local_capacity_scale": local_scale, "edge_capacity_scale": edge_scale, "cloud_capacity_scale": cloud_scale}
                profile = StaticProfile(
                    {"local": 0.30, "edge": 0.30, "cloud": 0.20},
                    capacities={
                        "local": DEFAULT_NODES[0].capacity_cycles_per_s * local_scale,
                        "edge": DEFAULT_NODES[1].capacity_cycles_per_s * edge_scale,
                        "cloud": DEFAULT_NODES[2].capacity_cycles_per_s * cloud_scale,
                    },
                )
                add(
                    "capacity_scaling",
                    FAMILY_PURPOSES["capacity_scaling"],
                    params,
                    _scenario(f"SW{index:05d}", "capacity_scaling", _task_sequence("C", 4, 50.0), profile, params),
                )

    # 3) Queue/load phase diagram.
    orders = ("uniform", "complex_concentrated", "urgent_concentrated", "random")
    for order in orders:
        for rate in (1.0, 2.0, 4.0, 8.0, 12.0, 20.0, 30.0):
            for multiplier in (0.5, 1.0, 2.0):
                tasks = workload_for_rate(rate, 24, order, seed + index)
                if multiplier != 1.0:
                    tasks = [
                        task_from_type(
                            task.task_id,
                            task.arrival_ms,
                            "A" if task.model_profile.startswith("A_") else "B" if task.model_profile.startswith("B_") else "C",
                            compute_multiplier=multiplier,
                        )
                        for task in tasks
                    ]
                params = {"order": order, "rate_per_s": rate, "compute_multiplier": multiplier, "task_count": len(tasks)}
                add(
                    "e2_load_phase",
                    FAMILY_PURPOSES["e2_load_phase"],
                    params,
                    _scenario(f"SW{index:05d}", "e2_load_phase", tuple(tasks), StaticProfile(), params),
                )

    # 4) Time-varying traces.
    for mode in ("periodic", "ramp", "burst", "random_walk"):
        for rate in (2.0, 8.0, 20.0):
            for trace_seed in (seed, seed + 17):
                tasks = tuple(workload_for_rate(rate, 30, "random", trace_seed))
                params = {"trace_mode": mode, "rate_per_s": rate, "trace_seed": trace_seed}
                profile = TraceProfile(max(task.arrival_ms for task in tasks) + 500.0, trace_seed, mode)
                add(
                    "e3_trace",
                    FAMILY_PURPOSES["e3_trace"],
                    params,
                    _scenario(f"SW{index:05d}", "e3_trace", tasks, profile, params),
                )

    # 5) Observation robustness grid.
    missing_options = {
        "none": frozenset(),
        "bandwidth": frozenset({"bandwidth_mbps"}),
        "capacity": frozenset({"capacity_cycles_per_s"}),
        "cpu": frozenset({"cpu_util"}),
        "bandwidth_capacity": frozenset({"bandwidth_mbps", "capacity_cycles_per_s"}),
    }
    base_tasks = tuple(workload_for_rate(8.0, 18, "random", seed + 700))
    for age in (0.0, 100.0, 500.0, 1_000.0, 2_000.0):
        for error in (0.0, 0.05, 0.10, 0.20, 0.40):
            for missing_name, missing_fields in missing_options.items():
                params = {"state_age_ms": age, "relative_error": error, "missing": missing_name}
                perturbation = ObservationPerturbation(age, error, missing_fields)
                add(
                    "e4_observation",
                    FAMILY_PURPOSES["e4_observation"],
                    params,
                    _scenario(f"SW{index:05d}", "e4_observation", base_tasks, StaticProfile(), params, perturbation),
                )

    # 6) API break-even grid. API latency is injected per case; the actual
    # endpoint can later replace the mock without changing case schema.
    for multiplier in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0):
        for api_latency in (0.0, 50.0, 100.0, 180.0, 300.0, 500.0):
            for input_multiplier in (0.5, 1.0, 2.0):
                params = {"compute_multiplier": multiplier, "api_latency_ms": api_latency, "input_multiplier": input_multiplier}
                tasks = _task_sequence("C", 16, 250.0, multiplier, input_multiplier)
                add(
                    "e5_api_break_even",
                    FAMILY_PURPOSES["e5_api_break_even"],
                    params,
                    _scenario(f"SW{index:05d}", "e5_api_break_even", tasks, StaticProfile(), params),
                )

    # 7) Random multi-factor exploration. This is deterministic for a fixed
    # seed and intentionally covers combinations not represented above.
    rng = np.random.default_rng(seed)
    for sample in range(random_samples):
        params = {
            "sample": sample,
            "local_load": round(float(rng.uniform(0.05, 0.90)), 4),
            "edge_load": round(float(rng.uniform(0.05, 0.95)), 4),
            "cloud_load": round(float(rng.uniform(0.05, 0.95)), 4),
            "edge_bandwidth_mbps": round(float(10 ** rng.uniform(0.0, 2.7)), 4),
            "cloud_bandwidth_mbps": round(float(10 ** rng.uniform(0.0, 2.9)), 4),
            "edge_rtt_ms": round(float(10 ** rng.uniform(0.7, 2.4)), 4),
            "cloud_rtt_ms": round(float(10 ** rng.uniform(1.3, 2.8)), 4),
            "compute_multiplier": round(float(10 ** rng.uniform(-0.4, 1.0)), 4),
            "rate_per_s": round(float(10 ** rng.uniform(0.0, 1.5)), 4),
            "state_age_ms": round(float(10 ** rng.uniform(0.0, 3.4)), 4),
            "relative_error": round(float(rng.uniform(0.0, 0.4)), 4),
        }
        task_type = "A" if sample % 3 == 0 else "C"
        tasks = _task_sequence(task_type, 12, max(20.0, 1_000.0 / params["rate_per_s"]), params["compute_multiplier"])
        profile = StaticProfile(
            {"local": params["local_load"], "edge": params["edge_load"], "cloud": params["cloud_load"]},
            {
                "edge": NetworkCondition(params["edge_bandwidth_mbps"], params["edge_rtt_ms"]),
                "cloud": NetworkCondition(params["cloud_bandwidth_mbps"], params["cloud_rtt_ms"]),
            },
        )
        perturbation = ObservationPerturbation(params["state_age_ms"], params["relative_error"])
        add(
            "boundary_random",
            FAMILY_PURPOSES["boundary_random"],
            params,
            _scenario(f"SW{index:05d}", "boundary_random", tasks, profile, params, perturbation),
        )

    return cases


def _summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(row["strategy"], []).append(row)
    summary = []
    for strategy, group in sorted(grouped.items()):
        latencies = np.asarray([float(row["end_to_end_ms"]) for row in group], dtype=float)
        regrets = [float(row["regret_ms"]) for row in group if row.get("regret_ms") not in {"", None, "nan"}]
        summary.append(
            {
                "strategy": strategy,
                "n": len(group),
                "mean_latency_ms": float(np.mean(latencies)),
                "p95_latency_ms": float(np.percentile(latencies, 95)),
                "deadline_miss_rate": float(np.mean([1.0 - float(row["deadline_met"]) for row in group])),
                "mean_decision_time_ms": float(np.mean([float(row["decision_time_ms"]) for row in group])),
                "mean_regret_ms": float(np.mean(regrets)) if regrets else None,
            }
        )
    return summary


def _result_text(summary: list[dict[str, Any]]) -> str:
    deployable = [item for item in summary if item["strategy"] not in {"greedy_oracle", "offline_oracle"}]
    if not deployable:
        return "沒有可部署策略結果。"
    winner = min(deployable, key=lambda item: (item["deadline_miss_rate"], item["mean_latency_ms"]))
    parts = [
        f"依 deadline miss rate 優先、平均 latency 次之，暫時最佳為 {winner['strategy']} "
        f"(mean={winner['mean_latency_ms']:.2f} ms, miss={winner['deadline_miss_rate']:.3f})。"
    ]
    by_name = {item["strategy"]: item for item in deployable}
    if "state" in by_name and "rule" in by_name:
        parts.append(f"State 相對 Rule 的 mean latency 差為 {by_name['state']['mean_latency_ms'] - by_name['rule']['mean_latency_ms']:.2f} ms。")
    if "ddqn" in by_name and "dqn" in by_name:
        parts.append(f"DDQN 相對 DQN 的 mean latency 差為 {by_name['ddqn']['mean_latency_ms'] - by_name['dqn']['mean_latency_ms']:.2f} ms。")
    if "api" in by_name:
        parts.append(f"API mean decision time 為 {by_name['api']['mean_decision_time_ms']:.2f} ms，需將此成本納入解讀。")
    return " ".join(parts)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run_exploration(
    config: dict[str, Any],
    output_dir: str | Path,
    dqn_checkpoint: Optional[str | Path] = None,
    ddqn_checkpoint: Optional[str | Path] = None,
    limit: Optional[int] = None,
    seed: int = 20261129,
    random_samples: int = 100,
    include_opensource: bool = False,
) -> Path:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    cases = generate_cases(seed, random_samples=random_samples)
    if limit is not None:
        cases = cases[:limit]
    base_strategies = build_strategies(
        config,
        dqn_checkpoint,
        ddqn_checkpoint,
        include_oracles=True,
        include_opensource=include_opensource,
    )
    all_rows: list[dict[str, Any]] = []
    index_rows: list[dict[str, Any]] = []
    family_counts: dict[str, int] = {}
    for case in cases:
        family_counts[case.family] = family_counts.get(case.family, 0) + 1
        case_dir = root / "experiments" / case.case_id
        case_dir.mkdir(parents=True, exist_ok=True)
        case_config = copy.deepcopy(config)
        api_latency = case.parameters.get("api_latency_ms")
        if api_latency is not None:
            case_config.setdefault("api", {})["simulated_latency_ms"] = float(api_latency)
        strategies = dict(base_strategies)
        if api_latency is not None:
            strategies["api"] = LlamaApiStrategy(MockLlamaClient(float(api_latency)))
        case_rows: list[dict[str, Any]] = []
        for strategy_name, strategy in strategies.items():
            case_rows.extend(run_scenario(case.scenario, strategy_name, strategy, case_config, seed))
        summary = _summarize(case_rows)
        result_text = _result_text(summary)
        for row in case_rows:
            row["sweep_case_id"] = case.case_id
            row["sweep_family"] = case.family
        _write_csv(case_dir / "task_results.csv", case_rows)
        (case_dir / "parameters.json").write_text(json.dumps(case.parameters, indent=2), encoding="utf-8")
        (case_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (case_dir / "purpose.md").write_text(
            f"# {case.case_id}\n\n"
            f"- Family: `{case.family}`\n"
            f"- Purpose: {case.purpose}\n"
            f"- Result: {result_text}\n\n"
            f"完整 task-level data 見 `task_results.csv`；參數見 `parameters.json`。\n",
            encoding="utf-8",
        )
        index_row = {
            "case_id": case.case_id,
            "family": case.family,
            "purpose": case.purpose,
            "result": result_text,
            "parameters_json": json.dumps(case.parameters, sort_keys=True),
        }
        index_rows.append(index_row)
        all_rows.extend(case_rows)

    _write_csv(root / "all_task_results.csv", all_rows)
    _write_csv(root / "experiment_index.csv", index_rows)
    (root / "run_manifest.json").write_text(
        json.dumps(
            {
                "seed": seed,
                "case_count": len(cases),
                "family_counts": family_counts,
                "strategies": list(base_strategies.keys()),
                "dqn_checkpoint": str(dqn_checkpoint) if dqn_checkpoint else None,
                "ddqn_checkpoint": str(ddqn_checkpoint) if ddqn_checkpoint else None,
                "include_opensource": include_opensource,
                "opensource_references": OPEN_SOURCE_REFERENCES if include_opensource else {},
                "note": "Exploratory sweep; machine-generated winner text is for discovery, not final statistical claims.",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (root / "README.md").write_text(
        "# Exploratory experiment sweep\n\n"
        "這個資料夾保存大量可追溯的排列組合實驗。每個子資料夾都有 parameters、purpose、summary 和完整 task-level raw data。\n\n"
        f"本次共執行 {len(cases)} 個 cases，策略包括：{', '.join(base_strategies.keys())}。\n\n"
        "注意：這是 hypothesis mining corpus。任何正式報告結果都必須從這裡挑選假設，再用預先鎖定的 seed、校準參數與統計 protocol 重跑。\n\n"
        "- `experiment_index.csv`: 每個實驗的目的、參數與自動摘要\n"
        "- `all_task_results.csv`: 所有 task-level raw rows\n"
        "- `experiments/SWxxxxx/`: 單一實驗完整資料\n"
        "- `run_manifest.json`: seed、case 數量、策略與 checkpoint\n",
        encoding="utf-8",
    )
    return root

