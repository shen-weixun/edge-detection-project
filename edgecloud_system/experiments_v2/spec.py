"""Formal E1--E5 specification for the face-authentication study.

The suite is deliberately question-driven:

* E1 asks who is best in the normal single-user case.
* E2 measures authentication quality from the measured face benchmark.
* E3 uses the four supplied network traces and keeps time as the x-axis.
* E4 increases concurrent request rate until the system saturates.
* E5 combines faults, cache/offline verification and recovery.

All endpoint choices use the heterogeneous endpoint model contract from
``edgecloud.workloads``. There is no same-model E1 control group in this
version because the application is explicitly intended to deploy three
different model sizes.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from edgecloud.core import NetworkCondition, Task
from edgecloud.workloads import NetworkTraceProfile, Scenario, StaticProfile, task_from_type, workload_for_rate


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

NORMAL_LOADS = {"local": 0.20, "edge": 0.20, "cloud": 0.20}
NORMAL_NETWORKS = {
    "edge": NetworkCondition(30.0, 5.0, 1.0, 0.0),
    "cloud": NetworkCondition(20.0, 30.0, 100.0, 0.001),
}
TRACE_DURATION_MS = 240_000.0


def _normal_profile(
    loads: dict[str, float] | None = None,
    networks: dict[str, NetworkCondition] | None = None,
) -> StaticProfile:
    return StaticProfile(loads or dict(NORMAL_LOADS), networks or dict(NORMAL_NETWORKS))


def _with_auth_metadata(task: Task, rng: np.random.Generator, genuine: int) -> Task:
    metadata = dict(task.metadata)
    metadata.update(
        {
            "is_genuine": int(genuine),
            "authentication_draw": float(rng.random()),
            "quality_source": "LFW + OODFace-style LFW-C measured InsightFace validation",
            "quality_datasets": ["LFW", "OODFace LFW-C"],
            "verification_mode": "1:1",
        }
    )
    return replace(task, metadata=metadata)


def _sequential_login_tasks(
    count: int,
    seed: int,
    *,
    interval_ms: float = 2_500.0,
    task_type: str = "A",
) -> tuple[Task, ...]:
    rng = np.random.default_rng(seed)
    return tuple(
        _with_auth_metadata(
            task_from_type(
                f"login_{seed}_{index:04d}",
                index * interval_ms,
                task_type,
                operation="login",
                registry_size=100,
            ),
            rng,
            1,
        )
        for index in range(count)
    )


def _quality_tasks(count: int, seed: int) -> tuple[Task, ...]:
    """Build a balanced 1:1 set; quality values come from LFW calibration."""

    rng = np.random.default_rng(seed)
    tasks: list[Task] = []
    for index in range(count):
        genuine = 1 if index < count // 2 else 0
        task = task_from_type(
            f"quality_{seed}_{index:04d}",
            index * 1_500.0,
            "A",
            operation="login",
            registry_size=100,
        )
        tasks.append(_with_auth_metadata(task, rng, genuine))
    return tuple(tasks)


def _dynamic_login_tasks(count: int, seed: int) -> tuple[Task, ...]:
    rng = np.random.default_rng(seed)
    tasks: list[Task] = []
    for index in range(count):
        task = task_from_type(
            f"dynamic_{seed}_{index:04d}",
            index * 1_000.0,
            "A" if index % 5 else "B",
            operation="login",
            registry_size=500,
        )
        tasks.append(_with_auth_metadata(task, rng, 1))
    return tuple(tasks)


def _offline_mixed_tasks(count: int, seed: int) -> tuple[Task, ...]:
    rng = np.random.default_rng(seed)
    tasks: list[Task] = []
    for index in range(count):
        operation = "register" if index % 8 == 0 else "login"
        task = task_from_type(
            f"recovery_{seed}_{index:04d}",
            index * 1_000.0,
            "B" if operation == "register" else "A",
            operation=operation,
            registry_size=500,
            metadata={
                "offline_registry_available": True,
                "registry_sync_policy": "local_edge_cache_then_cloud",
            },
        )
        if operation == "login":
            task = _with_auth_metadata(task, rng, 1)
        tasks.append(task)
    return tuple(tasks)


def _redesigned_e1(seed: int, smoke: bool) -> list[Scenario]:
    repetitions = 1 if smoke else 5
    count = 12 if smoke else 100
    scenarios: list[Scenario] = []
    for repetition in range(repetitions):
        scenarios.append(
            Scenario(
                name=f"normal_single_user_rep{repetition + 1}",
                experiment="E1",
                tasks=_sequential_login_tasks(count, seed + repetition),
                profile=_normal_profile(),
                metadata={
                    "purpose": "正常環境下的單人登入效能",
                    "description_zh": "正常環境、單人、逐次登入",
                    "chart_group": "normal_baseline",
                    "replication": repetition + 1,
                    "warmup_count": 10,
                    "same_model_control": False,
                    "ordered_axis": False,
                    "seed": seed + repetition,
                },
            )
        )
    return scenarios


def _redesigned_e2(seed: int, smoke: bool) -> list[Scenario]:
    return [
        Scenario(
            name="measured_1to1_verification",
            experiment="E2",
            tasks=_quality_tasks(20 if smoke else 200, seed),
            profile=_normal_profile(),
            metadata={
                "purpose": "以實測校準資料評估 1:1 人臉驗證品質",
                "description_zh": "真實模型校準的 1:1 驗證",
                "quality_source": "configs/face_benchmark.json + LFW + OODFace LFW-C",
                "quality_datasets": ["LFW", "OODFace LFW-C", "CPLFW (待取得)", "RMFRD (待取得)"],
                "quality_policy": "formal simulator uses frozen LFW calibration; real condition metrics are in face_e2e_validation.json",
                "verification_mode": "1:1",
                "balanced_genuine_impostor": True,
                "chart_group": "verification_quality",
                "ordered_axis": False,
                "seed": seed,
            },
        )
    ]


def _redesigned_e3(seed: int, smoke: bool) -> list[Scenario]:
    count = 20 if smoke else 240
    modes = (
        ("S01_bandwidth_degradation", "S01 頻寬逐漸下降", "逐漸惡化"),
        ("S02_sudden_congestion", "S02 網路突然壅塞", "突然壅塞與恢復"),
        ("S03_periodic_bandwidth", "S03 週期性頻寬波動", "週期性波動"),
        ("S04_rtt_fluctuation", "S04 RTT 波動", "固定頻寬、RTT 波動"),
    )
    result: list[Scenario] = []
    for index, (mode, label, short_label) in enumerate(modes):
        result.append(
            Scenario(
                name=mode,
                experiment="E3",
                tasks=_dynamic_login_tasks(count, seed + index),
                profile=NetworkTraceProfile(TRACE_DURATION_MS, seed + index, mode),
                metadata={
                    "purpose": "動態網路環境適應",
                    "description_zh": label,
                    "scenario_label_zh": short_label,
                    "trace_mode": mode,
                    "trace_duration_s": TRACE_DURATION_MS / 1000.0,
                    "chart_group": "network_trace",
                    "trace_order": index,
                    "ordered_axis": True,
                    "same_task_stream": True,
                    "seed": seed + index,
                },
            )
        )
    return result


def _redesigned_e4(seed: int, smoke: bool) -> list[Scenario]:
    rates = (0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 16.0) if not smoke else (0.5, 8.0)
    result: list[Scenario] = []
    for index, rate in enumerate(rates):
        result.append(
            Scenario(
                name=f"load_{rate:g}_per_s",
                experiment="E4",
                tasks=tuple(
                    workload_for_rate(
                        rate,
                        20 if smoke else 120,
                        "random",
                        seed + index,
                        registration_fraction=0.10,
                        registry_size=500 if rate < 8.0 else 1_000,
                    )
                ),
                profile=_normal_profile(),
                metadata={
                    "purpose": "多人負載擴展與系統飽和",
                    "description_zh": f"同時請求率 {rate:g} 次／秒",
                    "rate_per_s": rate,
                    "level_order": index,
                    "registration_fraction": 0.10,
                    "chart_group": "load_saturation",
                    "ordered_axis": True,
                    "seed": seed + index,
                },
            )
        )
    return result


def _redesigned_e5(seed: int, smoke: bool) -> list[Scenario]:
    definitions = (
        ("compound_anomaly", "複合異常：Edge 忙碌加 Cloud 頻寬下降", "s05_compound_anomaly", False),
        ("cloud_outage_offline_login", "Cloud 中斷：允許快取離線登入", "s06_cloud_outage_recovery", True),
        ("registration_sync_recovery", "註冊暫存：網路恢復後同步", "s07_edge_cache_recovery", True),
    )
    result: list[Scenario] = []
    for index, (name, label, mode, offline) in enumerate(definitions):
        result.append(
            Scenario(
                name=name,
                experiment="E5",
                tasks=(
                    _offline_mixed_tasks(20 if smoke else 180, seed + index)
                    if offline
                    else _dynamic_login_tasks(20 if smoke else 180, seed + index)
                ),
                profile=NetworkTraceProfile(TRACE_DURATION_MS, seed + index, mode),
                metadata={
                    "purpose": "複合異常、離線快取與服務恢復",
                    "description_zh": label,
                    "event_name_zh": label,
                    "event_start_ms": 70_000.0,
                    "event_end_ms": 150_000.0,
                    "offline_cache_enabled": offline,
                    "chart_group": "reliability_recovery",
                    "ordered_axis": True,
                    "seed": seed + index,
                },
            )
        )
    return result


def five_experiments(seed: int = 20261128, smoke: bool = False) -> list[Scenario]:
    """Return the final face-application E1--E5 workload suite."""

    return _redesigned_e1(seed, smoke) + _redesigned_e2(seed, smoke) + _redesigned_e3(seed, smoke) + _redesigned_e4(seed, smoke) + _redesigned_e5(seed, smoke)


six_experiments = five_experiments
