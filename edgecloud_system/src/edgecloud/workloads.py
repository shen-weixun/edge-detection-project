"""Reproducible task workloads and environment traces for E1--E5."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
from typing import Callable, Iterable, Mapping, Optional

import numpy as np

from .core import (
    ACTIONS,
    EnvironmentProfile,
    NetworkCondition,
    NodeConfig,
    ObservationPerturbation,
    Task,
)


@dataclass(frozen=True)
class TaskType:
    name: str
    input_size_bytes: int
    output_size_bytes: int
    compute_cycles: float
    deadline_ms: float
    priority: int
    face_profile: str
    workload_multiplier: float = 1.0


TASK_TYPES: Mapping[str, TaskType] = {
    # Calibrated application-like workload: A is a small interactive request,
    # B is a tighter urgent request, and C is a larger verification task.
    # The wider compute/deadline spread is intentional: it gives local, edge,
    # and cloud different operating regions instead of making cloud dominate
    # every task size.
    # A/B/C now describe workload complexity, not the model selected by the
    # destination.  The destination always chooses its own model pack below;
    # this multiplier keeps normal, urgent and complex requests distinct.
    "A": TaskType("A_normal_login", 3_000, 2_048, 85_000_000.0, 450.0, 1, "small", 1.0),
    "B": TaskType("B_urgent_login", 3_000, 2_048, 630_000_000.0, 850.0, 3, "medium", 1.35),
    "C": TaskType("C_complex_verification", 3_000, 2_048, 1_275_000_000.0, 1_500.0, 2, "large", 2.0),
}

# The application contract: every endpoint owns a different model.  The
# profile keys are calibrated InsightFace packs used by the simulator; the
# deployment names below are the intended endpoint models in the application.
# Keeping both names prevents a simulator calibration label from being
# mistaken for the final ESP-DL/NCNN/ONNX deployment artifact.
FACE_NODE_MODEL_PROFILES: Mapping[str, str] = {
    "local": "small",
    "edge": "medium",
    "cloud": "cloud_light",
}
FACE_NODE_MODEL_NAMES: Mapping[str, str] = {
    "local": "MFN_S8_V1",
    "edge": "MobileFaceNet",
    "cloud": "GhostNet ×1.3",
}
FACE_NODE_HARDWARE: Mapping[str, str] = {
    "local": "ESP32-S3-CAM N16R8",
    "edge": "二手 Orange Pi Zero 2",
    "cloud": "二手 HP t630 Thin Client",
}
FACE_NODE_RUNTIME: Mapping[str, str] = {
    "local": "ESP-DL",
    "edge": "NCNN",
    "cloud": "NCNN / ONNX",
}
FACE_NODE_PRECISION: Mapping[str, str] = {
    "local": "INT8",
    "edge": "FP32",
    "cloud": "FP32",
}
FACE_NODE_WEIGHT_MB: Mapping[str, float] = {
    "local": 1.2,
    "edge": 4.7,
    "cloud": 20.0,
}

# A fixed camera-frame payload is used for the network experiment.  The
# previous 3 KB benchmark payload represented a preprocessed/calibration
# artifact and made bandwidth changes almost invisible.  120 KB is a
# deliberately documented JPEG-frame simulation value; the actual camera
# payload must be re-measured before deployment.
CAMERA_INPUT_BYTES = 120_000
EMBEDDING_OUTPUT_BYTES = 2_048


FACE_BENCHMARK_PATH = Path(__file__).resolve().parents[2] / "configs" / "face_benchmark.json"
_FALLBACK_FACE_PROFILES: Mapping[str, Mapping[str, object]] = {
    "small": {"model_pack": "buffalo_sc", "embedding_dim": 512, "input_size_bytes": 3_000, "output_size_bytes": 2_048, "compute_cycles": 85_000_000.0, "capture_preprocess_p50_ms": 0.2, "database_search_ms_by_registry": {"100": 0.2}, "database_write_ms": 4.0, "threshold": 0.2, "tar": 1.0, "fmr": 0.01, "fnmr": 0.0, "identification_top1": 1.0},
    "medium": {"model_pack": "buffalo_s", "embedding_dim": 512, "input_size_bytes": 3_000, "output_size_bytes": 2_048, "compute_cycles": 630_000_000.0, "capture_preprocess_p50_ms": 0.2, "database_search_ms_by_registry": {"100": 0.2}, "database_write_ms": 4.0, "threshold": 0.2, "tar": 1.0, "fmr": 0.01, "fnmr": 0.0, "identification_top1": 1.0},
    "large": {"model_pack": "buffalo_l", "embedding_dim": 512, "input_size_bytes": 3_000, "output_size_bytes": 2_048, "compute_cycles": 1_275_000_000.0, "capture_preprocess_p50_ms": 0.2, "database_search_ms_by_registry": {"100": 0.2}, "database_write_ms": 4.0, "threshold": 0.2, "tar": 1.0, "fmr": 0.01, "fnmr": 0.0, "identification_top1": 1.0},
    # GhostNet x1.3 is the largest of the three deployment targets in this
    # study.  Its quality proxy is buffalo_l, while its compute calibration is
    # deliberately above MobileFaceNet so model-size and compute differences
    # remain visible in the endpoint comparison.
    "cloud_light": {"model_pack": "buffalo_l", "embedding_dim": 512, "input_size_bytes": 3_000, "output_size_bytes": 2_048, "compute_cycles": 1_050_000_000.0, "capture_preprocess_p50_ms": 0.2, "database_search_ms_by_registry": {"100": 0.2}, "database_write_ms": 4.0, "threshold": 0.1689618951082229, "tar": 1.0, "fmr": 0.010526315789473684, "fnmr": 0.0, "identification_top1": 1.0},
}


def _load_face_profiles() -> Mapping[str, Mapping[str, object]]:
    if not FACE_BENCHMARK_PATH.exists():
        return _FALLBACK_FACE_PROFILES
    try:
        payload = json.loads(FACE_BENCHMARK_PATH.read_text(encoding="utf-8"))
        profiles = payload.get("profiles", {})
        return profiles if profiles else _FALLBACK_FACE_PROFILES
    except (OSError, json.JSONDecodeError, TypeError):
        return _FALLBACK_FACE_PROFILES


FACE_PROFILES = _load_face_profiles()


def _face_database_ms(profile: Mapping[str, object], registry_size: int = 100) -> float:
    values = profile.get("database_search_ms_by_registry", {})
    if not isinstance(values, Mapping) or not values:
        return 0.2
    pairs = sorted((int(key), float(value)) for key, value in values.items())
    if registry_size <= pairs[0][0]:
        return pairs[0][1]
    if registry_size >= pairs[-1][0]:
        return pairs[-1][1]
    for (left_size, left_ms), (right_size, right_ms) in zip(pairs, pairs[1:]):
        if left_size <= registry_size <= right_size:
            fraction = (registry_size - left_size) / max(1, right_size - left_size)
            return left_ms + fraction * (right_ms - left_ms)
    return pairs[-1][1]


DEFAULT_NODES = (
    NodeConfig("local", 0.40e9, 1, 0.20, 0.0, 0.0, 0.0, 0.0),
    NodeConfig("edge", 3.0e9, 2, 0.20, 30.0, 5.0, 1.0, 0.0),
    NodeConfig("cloud", 4.0e9, 3, 0.20, 20.0, 30.0, 100.0, 0.001),
)


def task_from_type(
    task_id: str,
    arrival_ms: float,
    type_name: str,
    compute_multiplier: float = 1.0,
    input_multiplier: float = 1.0,
    deadline_multiplier: float = 1.0,
    metadata: Optional[dict] = None,
    operation: str = "login",
    registry_size: int = 100,
) -> Task:
    spec = TASK_TYPES[type_name]
    requested_profile = FACE_PROFILES.get(spec.face_profile, _FALLBACK_FACE_PROFILES[spec.face_profile])
    profile = requested_profile
    if operation == "register":
        profile_name = "medium"
        profile = FACE_PROFILES.get(profile_name, _FALLBACK_FACE_PROFILES[profile_name])
        deadline = max(spec.deadline_ms, 1_500.0)
        priority = 2
        database_ms = float(profile.get("database_write_ms", 4.0))
        workload_multiplier = 5.0
    else:
        profile_name = spec.face_profile
        deadline = spec.deadline_ms
        priority = spec.priority
        database_ms = _face_database_ms(profile, registry_size)
        workload_multiplier = spec.workload_multiplier
    # Endpoint model cost is independent from the requested task class.  A
    # complex request may require more work, but Local/Edge/Cloud still use
    # small/medium/large respectively.
    endpoint_model_profiles = dict(FACE_NODE_MODEL_PROFILES)
    endpoint_compute_cycles = {
        node: float(FACE_PROFILES.get(model, _FALLBACK_FACE_PROFILES[model]).get("compute_cycles", spec.compute_cycles))
        * workload_multiplier
        * compute_multiplier
        for node, model in endpoint_model_profiles.items()
    }
    endpoint_input_sizes = {
        node: CAMERA_INPUT_BYTES for node in endpoint_model_profiles
    }
    endpoint_output_sizes = {
        node: int(FACE_PROFILES.get(model, _FALLBACK_FACE_PROFILES[model]).get("output_size_bytes", spec.output_size_bytes))
        for node, model in endpoint_model_profiles.items()
    }
    endpoint_database_ms = {
        node: float(
            FACE_PROFILES.get(model, _FALLBACK_FACE_PROFILES[model]).get("database_write_ms", 4.0)
            if operation == "register"
            else _face_database_ms(FACE_PROFILES.get(model, _FALLBACK_FACE_PROFILES[model]), registry_size)
        )
        for node, model in endpoint_model_profiles.items()
    }
    endpoint_model_quality = {
        node: float(FACE_PROFILES.get(model, _FALLBACK_FACE_PROFILES[model]).get("identification_top1", 1.0))
        for node, model in endpoint_model_profiles.items()
    }
    endpoint_authentication = {
        node: {
            "tar": float(FACE_PROFILES.get(model, _FALLBACK_FACE_PROFILES[model]).get("tar", 1.0)),
            "fmr": float(FACE_PROFILES.get(model, _FALLBACK_FACE_PROFILES[model]).get("fmr", 0.01)),
            "fnmr": float(FACE_PROFILES.get(model, _FALLBACK_FACE_PROFILES[model]).get("fnmr", 0.0)),
            "identification_top1": float(FACE_PROFILES.get(model, _FALLBACK_FACE_PROFILES[model]).get("identification_top1", 1.0)),
        }
        for node, model in endpoint_model_profiles.items()
    }
    task_metadata = dict(metadata or {})
    task_metadata.update(
        {
            "application": "face",
            "operation": operation,
            "face_profile": profile_name,
            "embedding_model": profile.get("model_pack", profile_name),
            "registry_size": registry_size,
            "embedding_payload_bytes": EMBEDDING_OUTPUT_BYTES,
            "capture_preprocess_ms": float(profile.get("capture_preprocess_p50_ms", 0.2)),
            "database_ms": database_ms,
            "response_ms": 2.0,
            "authentication_mode": "1:N_identification",
            "similarity_threshold": float(profile.get("threshold", 0.2)),
            "is_genuine": 1,
            "authentication_accepted": 1,
            "similarity_score": min(0.99, float(profile.get("threshold", 0.2)) + 0.05),
            "requested_face_profile": profile_name,
            "endpoint_model_profiles": endpoint_model_profiles,
            "endpoint_model_names": dict(FACE_NODE_MODEL_NAMES),
            "endpoint_hardware": dict(FACE_NODE_HARDWARE),
            "endpoint_runtime": dict(FACE_NODE_RUNTIME),
            "endpoint_precision": dict(FACE_NODE_PRECISION),
            "endpoint_weight_mb": dict(FACE_NODE_WEIGHT_MB),
            "endpoint_model_packs": {
                node: str(FACE_PROFILES.get(model, _FALLBACK_FACE_PROFILES[model]).get("model_pack", model))
                for node, model in endpoint_model_profiles.items()
            },
            "endpoint_compute_cycles": endpoint_compute_cycles,
            "endpoint_input_sizes": endpoint_input_sizes,
            "endpoint_output_sizes": endpoint_output_sizes,
            "endpoint_database_ms": endpoint_database_ms,
            "endpoint_model_quality": endpoint_model_quality,
            "endpoint_authentication": endpoint_authentication,
            "registration_pose_count": 5 if operation == "register" else 1,
        }
    )
    return Task(
        task_id=task_id,
        arrival_ms=arrival_ms,
        input_size_bytes=max(1, int(round(CAMERA_INPUT_BYTES * input_multiplier))),
        output_size_bytes=EMBEDDING_OUTPUT_BYTES,
        compute_cycles=endpoint_compute_cycles["local"],
        deadline_ms=deadline * deadline_multiplier,
        priority=priority,
        model_profile=f"{operation}_{profile_name}",
        embedding_dim=int(profile.get("embedding_dim", 512)),
        template_store="cloud",
        metadata=task_metadata,
        endpoint_model_profiles=endpoint_model_profiles,
        endpoint_compute_cycles=endpoint_compute_cycles,
        endpoint_input_sizes=endpoint_input_sizes,
        endpoint_output_sizes=endpoint_output_sizes,
        endpoint_database_ms=endpoint_database_ms,
        endpoint_model_quality=endpoint_model_quality,
    )


def make_tasks(
    sequence: Iterable[str],
    interarrival_ms: float = 250.0,
    seed: int = 0,
    jitter_ms: float = 0.0,
    compute_multiplier: float = 1.0,
    task_prefix: str = "task",
) -> list[Task]:
    rng = np.random.default_rng(seed)
    tasks: list[Task] = []
    for index, type_name in enumerate(sequence):
        jitter = float(rng.uniform(-jitter_ms, jitter_ms)) if jitter_ms else 0.0
        arrival = max(0.0, index * interarrival_ms + jitter)
        tasks.append(
            task_from_type(
                f"{task_prefix}_{index:04d}",
                arrival,
                type_name,
                compute_multiplier=compute_multiplier,
            )
        )
    return tasks


def workload_for_rate(
    rate_per_s: float,
    task_count: int = 48,
    order: str = "random",
    seed: int = 0,
    registration_fraction: float = 0.0,
    registry_size: int = 100,
) -> list[Task]:
    if rate_per_s <= 0:
        raise ValueError("rate_per_s must be positive")
    rng = np.random.default_rng(seed)
    type_names = list("ABC")
    if order == "uniform":
        sequence = [type_names[i % 3] for i in range(task_count)]
    elif order == "complex_concentrated":
        sequence = list("C" * (task_count // 3) + "A" * (task_count // 3) + "B" * (task_count - 2 * (task_count // 3)))
    elif order == "urgent_concentrated":
        sequence = list("A" * (task_count // 3) + "B" * (task_count // 3) + "C" * (task_count - 2 * (task_count // 3)))
    elif order == "random":
        sequence = [str(rng.choice(type_names)) for _ in range(task_count)]
    else:
        raise ValueError(f"Unknown task order {order}")
    tasks: list[Task] = []
    for index, type_name in enumerate(sequence):
        operation = "register" if rng.random() < registration_fraction else "login"
        jitter = float(rng.uniform(-min(25.0, 0.15 * 1_000.0 / rate_per_s), min(25.0, 0.15 * 1_000.0 / rate_per_s)))
        task = task_from_type(
            f"{order}_{int(rate_per_s)}_{index:04d}",
            max(0.0, index * 1_000.0 / rate_per_s + jitter),
            type_name,
            operation=operation,
            registry_size=registry_size,
        )
        if operation == "login":
            metadata = dict(task.metadata)
            genuine = int(rng.random() >= 0.10)
            # Draw once per request; the chosen endpoint later applies the
            # TAR/FMR of its own model profile in runner._metric_row.
            authentication_draw = float(rng.random())
            metadata.update(
                {
                    "is_genuine": genuine,
                    "authentication_draw": authentication_draw,
                }
            )
            task = replace(task, metadata=metadata)
        tasks.append(task)
    return tasks


class StaticProfile(EnvironmentProfile):
    def __init__(
        self,
        background_loads: Optional[Mapping[str, float]] = None,
        networks: Optional[Mapping[str, NetworkCondition]] = None,
        capacities: Optional[Mapping[str, float]] = None,
    ) -> None:
        self.background_loads = dict(background_loads or {})
        self.networks = dict(networks or {})
        self.capacities = dict(capacities or {})

    def background_load(self, node: NodeConfig, time_ms: float) -> float:
        return self.background_loads.get(node.name, node.base_background_load)

    def network(self, node: NodeConfig, time_ms: float) -> NetworkCondition:
        condition = self.networks.get(
            node.name,
            NetworkCondition(node.bandwidth_mbps, node.rtt_ms, node.distance_km, node.packet_loss_rate),
        )
        distance = condition.distance_km if condition.distance_km > 0 else node.distance_km
        return NetworkCondition(condition.bandwidth_mbps, condition.rtt_ms, distance, condition.packet_loss_rate)

    def capacity_cycles_per_s(self, node: NodeConfig, time_ms: float) -> float:
        return self.capacities.get(node.name, node.capacity_cycles_per_s)


class NetworkTraceProfile(EnvironmentProfile):
    """Four application-facing network traces used by E3.

    The trace is expressed as a multiplier over the node's configured
    baseline, so changing the target hardware/network baseline does not
    silently invalidate the scenario definition.  S01--S04 correspond to the
    four supplied diagrams: gradual bandwidth degradation, sudden congestion
    and recovery, periodic bandwidth fluctuation, and RTT fluctuation with
    fixed bandwidth.
    """

    def __init__(
        self,
        duration_ms: float,
        seed: int,
        mode: str,
        base_nodes: Iterable[NodeConfig] = DEFAULT_NODES,
    ) -> None:
        self.duration_ms = float(duration_ms)
        self.seed = int(seed)
        self.mode = str(mode).lower()
        self.base_nodes = {node.name: node for node in base_nodes}
        self.grid_ms = np.linspace(0.0, self.duration_ms, 1201)
        self._loads: dict[str, np.ndarray] = {}
        self._bandwidth: dict[str, np.ndarray] = {}
        self._rtt: dict[str, np.ndarray] = {}
        for node in base_nodes:
            self._make_node_trace(node)

    def _make_node_trace(self, node: NodeConfig) -> None:
        t = self.grid_ms / 1000.0
        fraction = np.clip(self.grid_ms / max(1.0, self.duration_ms), 0.0, 1.0)
        loads = np.full_like(t, node.base_background_load, dtype=float)
        loads += 0.015 * np.sin(t / 7.0 + (self.seed % 11))
        bandwidth = np.ones_like(t, dtype=float)
        rtt = np.ones_like(t, dtype=float)

        if self.mode == "s01_bandwidth_degradation":
            if node.name == "edge":
                bandwidth = 1.0 - 0.96 * fraction
                rtt = 1.0 + 1.2 * fraction
            elif node.name == "cloud":
                bandwidth = 1.0 - 0.95 * fraction
                rtt = 1.0 + 1.8 * fraction
        elif self.mode == "s02_sudden_congestion":
            event = (self.grid_ms >= 0.33 * self.duration_ms) & (self.grid_ms < 0.58 * self.duration_ms)
            if node.name == "edge":
                bandwidth[event] = 0.04
                rtt[event] = 5.0
            elif node.name == "cloud":
                bandwidth[event] = 0.05
                rtt[event] = 4.0
            loads[event] += {"local": 0.30, "edge": 0.55, "cloud": 0.25}[node.name]
        elif self.mode == "s03_periodic_bandwidth":
            cycles = 3.0
            wave = (np.sin(2.0 * math.pi * cycles * fraction - math.pi / 2.0) + 1.0) / 2.0
            if node.name == "edge":
                bandwidth = 0.05 + 0.95 * wave
                rtt = 1.0 + 1.3 * (1.0 - wave)
            elif node.name == "cloud":
                bandwidth = 0.05 + 0.95 * wave
                rtt = 1.0 + 2.0 * (1.0 - wave)
        elif self.mode == "s04_rtt_fluctuation":
            pulse = np.zeros_like(fraction)
            for center in (0.25, 0.54, 0.80):
                pulse += np.exp(-((fraction - center) / 0.055) ** 2)
            if node.name == "edge":
                rtt = 1.0 + 3.0 * pulse
            elif node.name == "cloud":
                rtt = 1.0 + 8.0 * pulse
        elif self.mode == "s05_compound_anomaly":
            event = (self.grid_ms >= 0.31 * self.duration_ms) & (self.grid_ms < 0.63 * self.duration_ms)
            if node.name == "edge":
                loads[event] += 0.55
                bandwidth[event] = 0.25
                rtt[event] = 2.5
            elif node.name == "cloud":
                bandwidth[event] = 0.08
                rtt[event] = 4.0
        elif self.mode == "s06_cloud_outage_recovery":
            event = (self.grid_ms >= 0.29 * self.duration_ms) & (self.grid_ms < 0.54 * self.duration_ms)
            if node.name == "cloud":
                bandwidth[event] = 0.0
                rtt[event] = 12.0
        elif self.mode == "s07_edge_cache_recovery":
            event = (self.grid_ms >= 0.38 * self.duration_ms) & (self.grid_ms < 0.65 * self.duration_ms)
            if node.name == "edge":
                loads[event] += 0.60
                bandwidth[event] = 0.30
                rtt[event] = 2.2
            if node.name == "cloud":
                bandwidth[event] = 0.15
                rtt[event] = 3.5

        self._loads[node.name] = np.clip(loads, 0.0, 0.97)
        self._bandwidth[node.name] = np.clip(bandwidth, 0.0, 1.2)
        self._rtt[node.name] = np.maximum(rtt, 1.0)

    def _value(self, values: np.ndarray, time_ms: float) -> float:
        return float(np.interp(time_ms, self.grid_ms, values))

    def background_load(self, node: NodeConfig, time_ms: float) -> float:
        return self._value(self._loads[node.name], time_ms)

    def network(self, node: NodeConfig, time_ms: float) -> NetworkCondition:
        return NetworkCondition(
            node.bandwidth_mbps * self._value(self._bandwidth[node.name], time_ms),
            node.rtt_ms * self._value(self._rtt[node.name], time_ms),
            node.distance_km,
            node.packet_loss_rate,
        )


class TraceProfile(EnvironmentProfile):
    def __init__(
        self,
        duration_ms: float,
        seed: int,
        mode: str,
        base_nodes: Iterable[NodeConfig] = DEFAULT_NODES,
    ) -> None:
        self.duration_ms = duration_ms
        self.seed = seed
        self.mode = mode
        self.base_nodes = {node.name: node for node in base_nodes}
        self.rng = np.random.default_rng(seed)
        self.grid_ms = np.arange(0.0, duration_ms + 100.0, 100.0)
        self._load: dict[str, np.ndarray] = {}
        self._bw_factor: dict[str, np.ndarray] = {}
        for index, node_name in enumerate(ACTIONS):
            self._load[node_name] = self._make_trace(index, kind="load")
            self._bw_factor[node_name] = self._make_trace(index + 10, kind="bw")

    def _make_trace(self, index: int, kind: str) -> np.ndarray:
        local_rng = np.random.default_rng(self.seed + index * 997)
        n = len(self.grid_ms)
        t = self.grid_ms / max(1.0, self.duration_ms)
        if self.mode == "periodic":
            if kind == "load":
                return np.clip(0.05 + 0.85 * (1.0 + np.sin(2 * math.pi * t * 3.0)) / 2.0, 0.0, 0.95)
            return np.clip(1.20 - 1.05 * (1.0 + np.sin(2 * math.pi * t * 3.0)) / 2.0, 0.15, 1.2)
        if self.mode == "ramp":
            if kind == "load":
                return np.clip(0.05 + 0.90 * t, 0.0, 0.95)
            return np.clip(1.20 - 1.05 * t, 0.15, 1.2)
        if self.mode == "burst":
            result = np.full(n, 0.10 if kind == "load" else 1.20)
            for start in (0.25, 0.62, 0.84):
                mask = (t >= start) & (t < start + 0.08)
                result[mask] = 0.95 if kind == "load" else 0.12
            return result
        if self.mode == "network_drop":
            if kind == "load":
                # A remote-path outage raises work on the remaining nodes and
                # then lets the system recover, rather than changing CPU only.
                return np.where(
                    (t >= 0.35) & (t < 0.60),
                    0.88,
                    np.clip(0.15 + 0.10 * np.sin(2 * math.pi * t), 0.05, 0.30),
                )
            return np.where((t >= 0.35) & (t < 0.60), 0.10, 1.10)
        # Random walk is the intentionally hard-to-predict trace.
        steps = local_rng.normal(0.0, 0.12 if kind == "load" else 0.16, n)
        values = np.cumsum(steps)
        values -= values.min()
        values /= max(1e-9, values.max())
        if kind == "load":
            return np.clip(0.05 + 0.90 * values, 0.0, 0.95)
        return np.clip(0.15 + 1.05 * (1.0 - values), 0.1, 1.2)

    def _value(self, values: np.ndarray, time_ms: float) -> float:
        return float(np.interp(time_ms, self.grid_ms, values))

    def background_load(self, node: NodeConfig, time_ms: float) -> float:
        return self._value(self._load[node.name], time_ms)

    def network(self, node: NodeConfig, time_ms: float) -> NetworkCondition:
        factor = self._value(self._bw_factor[node.name], time_ms)
        return NetworkCondition(node.bandwidth_mbps * factor, node.rtt_ms * (2.0 - factor), node.distance_km, node.packet_loss_rate)


class EventTraceProfile(EnvironmentProfile):
    """Deterministic normal -> event -> recovery profiles for E5.

    The event window is deliberately shared across modes so the dynamic
    experiment can compare reaction and recovery under the same clock.  A
    small deterministic oscillation keeps the signal from becoming an
    unrealistic perfectly flat step while preserving a clear event boundary.
    """

    def __init__(
        self,
        duration_ms: float,
        seed: int,
        mode: str,
        event_start_ms: float = 3_000.0,
        event_end_ms: float = 5_000.0,
        base_nodes: Iterable[NodeConfig] = DEFAULT_NODES,
    ) -> None:
        self.duration_ms = duration_ms
        self.seed = seed
        self.mode = mode
        self.event_start_ms = event_start_ms
        self.event_end_ms = event_end_ms
        self.base_nodes = {node.name: node for node in base_nodes}
        self.grid_ms = np.arange(0.0, duration_ms + 100.0, 100.0)
        self._loads: dict[str, np.ndarray] = {}
        self._bandwidth: dict[str, np.ndarray] = {}
        self._rtt: dict[str, np.ndarray] = {}
        for node in base_nodes:
            loads, bandwidth, rtt = self._make_trace(node)
            self._loads[node.name] = loads
            self._bandwidth[node.name] = bandwidth
            self._rtt[node.name] = rtt

    def _make_trace(self, node: NodeConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        loads = np.full(len(self.grid_ms), node.base_background_load, dtype=float)
        bandwidth = np.ones(len(self.grid_ms), dtype=float)
        rtt = np.ones(len(self.grid_ms), dtype=float)
        in_event = (self.grid_ms >= self.event_start_ms) & (self.grid_ms < self.event_end_ms)
        phase = self.grid_ms / 1000.0 + (self.seed % 17) * 0.1
        wobble = 0.025 * np.sin(phase * 1.7)

        if self.mode in {"peak_recovery", "mixed_recovery"}:
            load_add = {"local": 0.48, "edge": 0.62, "cloud": 0.28}[node.name]
            loads[in_event] += load_add
            bandwidth[in_event] *= {"local": 1.0, "edge": 0.72, "cloud": 0.62}[node.name]
            rtt[in_event] *= {"local": 1.0, "edge": 1.45, "cloud": 1.75}[node.name]
        if self.mode in {"cloud_network_drop", "mixed_recovery"} and node.name == "cloud":
            bandwidth[in_event] *= 0.12
            rtt[in_event] *= 2.8
        if self.mode == "edge_cpu_burst" and node.name == "edge":
            loads[in_event] += 0.70
            bandwidth[in_event] *= 0.80
            rtt[in_event] *= 1.35

        loads = np.clip(loads + wobble, 0.0, 0.97)
        bandwidth = np.clip(bandwidth, 0.05, 1.2)
        rtt = np.maximum(rtt, 1.0)
        return loads, bandwidth, rtt

    def _value(self, values: np.ndarray, time_ms: float) -> float:
        return float(np.interp(time_ms, self.grid_ms, values))

    def background_load(self, node: NodeConfig, time_ms: float) -> float:
        return self._value(self._loads[node.name], time_ms)

    def network(self, node: NodeConfig, time_ms: float) -> NetworkCondition:
        return NetworkCondition(
            node.bandwidth_mbps * self._value(self._bandwidth[node.name], time_ms),
            node.rtt_ms * self._value(self._rtt[node.name], time_ms),
            node.distance_km,
            node.packet_loss_rate,
        )


@dataclass(frozen=True)
class Scenario:
    name: str
    experiment: str
    tasks: tuple[Task, ...]
    profile: EnvironmentProfile
    perturbation: ObservationPerturbation = ObservationPerturbation()
    metadata: Mapping[str, object] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.metadata is None:
            object.__setattr__(self, "metadata", {})


def e1_scenarios(seed: int = 20261128) -> list[Scenario]:
    """Ten controlled conflict snapshots with deliberately different task scales."""
    definitions = [
        ("S01_local_idle_slow", {"local": 0.25, "edge": 0.78, "cloud": 0.10}, {"local": 1.2e9}, {}),
        ("S02_local_busy_small_task", {"local": 0.92, "edge": 0.18, "cloud": 0.20}, {"local": 2.0e9}, {}),
        ("S03_edge_low_rtt_long_queue", {"local": 0.20, "edge": 0.88, "cloud": 0.20}, {}, {"edge": NetworkCondition(120.0, 3.0)}),
        ("S04_edge_high_cpu_capacity_remains", {"local": 0.20, "edge": 0.92, "cloud": 0.20}, {"edge": 14.0e9}, {}),
        ("S05_cloud_fast_but_low_bandwidth", {"local": 0.20, "edge": 0.30, "cloud": 0.10}, {"cloud": 12.0e9}, {"cloud": NetworkCondition(2.0, 155.0)}),
        ("S06_cloud_high_rtt_large_task", {"local": 0.20, "edge": 0.30, "cloud": 0.10}, {}, {"cloud": NetworkCondition(30.0, 260.0)}),
        ("S07_equal_cpu_heterogeneous_hw", {"local": 0.30, "edge": 0.30, "cloud": 0.30}, {"local": 1.0e9, "edge": 8.0e9, "cloud": 16.0e9}, {}),
        ("S08_unequal_cpu_equal_completion", {"local": 0.70, "edge": 0.40, "cloud": 0.10}, {"local": 2.0e9, "edge": 8.0e9, "cloud": 16.0e9}, {}),
        ("S09_edge_bandwidth_cloud_capacity", {"local": 0.20, "edge": 0.30, "cloud": 0.10}, {"cloud": 28.0e9}, {"edge": NetworkCondition(8.0, 45.0)}),
        ("S10_all_factors_conflict", {"local": 0.60, "edge": 0.78, "cloud": 0.15}, {"cloud": 10.0e9}, {"cloud": NetworkCondition(10.0, 280.0)}),
    ]
    task_types = ("A", "B", "B", "C", "C", "C", "A", "B", "C", "C")
    result: list[Scenario] = []
    for index, (name, loads, capacities, networks) in enumerate(definitions):
        task = task_from_type(f"e1_{index:02d}", 0.0, task_types[index])
        result.append(
            Scenario(
                name=name,
                experiment="E1",
                tasks=(task,),
                profile=StaticProfile(loads, networks, capacities),
                metadata={
                    "capability": "multi_factor_decision_quality",
                    "chart_group": "snapshot_conflicts",
                    "scenario_order": index,
                    "ordered_axis": False,
                    "seed": seed,
                },
            )
        )
    return result


def e2_scenarios(seed: int = 20261128, tasks_per_scenario: int = 36) -> list[Scenario]:
    orders = {
        "S01_login_only": ("uniform", 0.00),
        "S02_general_mix": ("complex_concentrated", 0.05),
        "S03_registration_heavy": ("urgent_concentrated", 0.30),
        "S04_registration_only": ("random", 1.00),
    }
    rates = {"low": 1.5, "medium": 10.0, "high": 24.0}
    result: list[Scenario] = []
    for order_name, (order, registration_fraction) in orders.items():
        for rate_name, rate in rates.items():
            tasks = workload_for_rate(
                rate,
                tasks_per_scenario,
                order,
                seed + len(result),
                registration_fraction=registration_fraction,
                registry_size=100 if rate_name == "low" else (500 if rate_name == "medium" else 1_000),
            )
            if rate_name == "low":
                profile = StaticProfile(
                    {"local": 0.05, "edge": 0.12, "cloud": 0.10},
                    {"edge": NetworkCondition(150.0, 5.0), "cloud": NetworkCondition(60.0, 155.0)},
                )
            elif rate_name == "medium":
                profile = StaticProfile(
                    {"local": 0.15, "edge": 0.35, "cloud": 0.25},
                    {"edge": NetworkCondition(60.0, 15.0), "cloud": NetworkCondition(30.0, 190.0)},
                )
            else:
                profile = StaticProfile(
                    {"local": 0.35, "edge": 0.62, "cloud": 0.48},
                    {"edge": NetworkCondition(12.0, 70.0), "cloud": NetworkCondition(10.0, 300.0)},
                )
            result.append(
                Scenario(
                    name=f"{order_name}_{rate_name}",
                    experiment="E2",
                    tasks=tuple(tasks),
                    profile=profile,
                metadata={
                    "order": order,
                    "order_label": order_name,
                    "rate_level": rate_name,
                    "rate_order": {"low": 0, "medium": 1, "high": 2}[rate_name],
                    "rate_per_s": rate,
                    "chart_group": "load_matrix",
                    "ordered_axis": False,
                    "seed": seed + len(result),
                    "registration_fraction": registration_fraction,
                    "distance_regime": "edge_1km_cloud_100km",
                },
                )
            )
    return result


def e3_scenarios(seed: int = 20261128, tasks_per_scenario: int = 48) -> list[Scenario]:
    result: list[Scenario] = []
    for mode in ("periodic", "ramp", "burst", "random_walk"):
        tasks = workload_for_rate(12.0, tasks_per_scenario, "random", seed + len(result))
        result.append(
            Scenario(
                name=f"{mode}_trace",
                experiment="E3",
                tasks=tuple(tasks),
                profile=TraceProfile(max(task.arrival_ms for task in tasks) + 500.0, seed + len(result), mode),
                metadata={"trace_mode": mode, "chart_group": "time_trace", "ordered_axis": True, "trace_order": len(result)},
            )
        )
    # Same present value, different history: the key paired test.
    tasks = tuple(workload_for_rate(12.0, tasks_per_scenario, "uniform", seed + 20))
    result.append(
        Scenario(
            name="same_present_deteriorating",
            experiment="E3",
            tasks=tasks,
            profile=TraceProfile(max(task.arrival_ms for task in tasks) + 500.0, seed + 20, "ramp"),
            metadata={"paired_present": "60_percent_load", "history": "deteriorating", "chart_group": "time_trace", "ordered_axis": True, "trace_order": len(result)},
        )
    )
    result.append(
        Scenario(
            name="same_present_recovering",
            experiment="E3",
            tasks=tasks,
            profile=TraceProfile(max(task.arrival_ms for task in tasks) + 500.0, seed + 21, "periodic"),
            metadata={"paired_present": "60_percent_load", "history": "recovering", "chart_group": "time_trace", "ordered_axis": True, "trace_order": len(result)},
        )
    )
    tasks = tuple(workload_for_rate(12.0, tasks_per_scenario, "random", seed + 22))
    result.append(
        Scenario(
            name="network_drop_recovery",
            experiment="E3",
            tasks=tasks,
            profile=TraceProfile(max(task.arrival_ms for task in tasks) + 500.0, seed + 22, "network_drop"),
            metadata={"trace_mode": "network_drop", "recovery": True, "chart_group": "time_trace", "ordered_axis": True, "trace_order": len(result)},
        )
    )
    return result


def e4_scenarios(seed: int = 20261128, tasks_per_scenario: int = 36) -> list[Scenario]:
    base_tasks = tuple(workload_for_rate(12.0, tasks_per_scenario, "random", seed))
    settings = [
        ("S01_clean", ObservationPerturbation(), StaticProfile(), "clean", "baseline", 0.0),
        ("S02_stale_100ms", ObservationPerturbation(state_age_ms=100.0), StaticProfile(), "stale", "state_age_ms", 100.0),
        ("S03_stale_500ms", ObservationPerturbation(state_age_ms=500.0), StaticProfile(), "stale", "state_age_ms", 500.0),
        ("S04_stale_1000ms", ObservationPerturbation(state_age_ms=1000.0), StaticProfile(), "stale", "state_age_ms", 1000.0),
        ("S05_error_5pct", ObservationPerturbation(relative_error=0.05), StaticProfile(), "error", "relative_error_pct", 5.0),
        ("S06_error_10pct", ObservationPerturbation(relative_error=0.10), StaticProfile(), "error", "relative_error_pct", 10.0),
        ("S07_error_20pct", ObservationPerturbation(relative_error=0.20), StaticProfile(), "error", "relative_error_pct", 20.0),
        ("S08_missing_bandwidth", ObservationPerturbation(missing_fields=frozenset({"bandwidth_mbps"})), StaticProfile(), "categorical", "category", "missing bandwidth"),
        ("S09_unknown_hardware", ObservationPerturbation(missing_fields=frozenset({"capacity_cycles_per_s"})), StaticProfile(), "categorical", "category", "missing capacity"),
        ("S10_compound_anomaly", ObservationPerturbation(state_age_ms=500.0, relative_error=0.10, missing_fields=frozenset({"bandwidth_mbps"})), StaticProfile(), "categorical", "category", "compound anomaly"),
        ("S11_edge_unavailable", ObservationPerturbation(), StaticProfile(networks={"edge": NetworkCondition(0.0, 500.0, 1.0)}), "categorical", "category", "Edge unavailable"),
        ("S12_cloud_unavailable", ObservationPerturbation(), StaticProfile(networks={"cloud": NetworkCondition(0.0, 1_000.0, 100.0)}), "categorical", "category", "Cloud unavailable"),
    ]
    return [
        Scenario(
            name,
            "E4",
            base_tasks,
            profile,
            perturbation,
            {
                "seed": seed,
                "failure_mode": name,
                "chart_group": f"robustness_{group}",
                "robustness_group": group,
                "axis_name": axis_name,
                "axis_value": axis_value,
                "ordered_axis": group in {"stale", "error"},
            },
        )
        for name, perturbation, profile, group, axis_name, axis_value in settings
    ]


def e5_scenarios(seed: int = 20261128, tasks_per_scenario: int = 24) -> list[Scenario]:
    result: list[Scenario] = []
    for multiplier in (0.5, 1.0, 2.0, 4.0, 8.0):
        sequence = ["A" if i % 2 == 0 else "C" for i in range(tasks_per_scenario)]
        tasks = [
            task_from_type(
                f"work_{multiplier:g}_{i:03d}",
                i * 250.0,
                type_name,
                compute_multiplier=multiplier,
            )
            for i, type_name in enumerate(sequence)
        ]
        result.append(
            Scenario(
                name=f"compute_{multiplier:g}x",
                experiment="E5",
                tasks=tuple(tasks),
                profile=StaticProfile(),
                metadata={
                    "compute_multiplier": multiplier,
                    "decision_reuse": "per_task",
                    "chart_group": "compute_scaling",
                    "axis_name": "compute_multiplier",
                    "axis_value": multiplier,
                    "ordered_axis": True,
                },
            )
        )
    return result


def all_scenarios(seed: int = 20261128, smoke: bool = False) -> list[Scenario]:
    if smoke:
        return e1_scenarios(seed)[:2] + e2_scenarios(seed, 12)[:2] + e3_scenarios(seed, 12)[:1] + e4_scenarios(seed, 12)[:2] + e5_scenarios(seed, 8)[:1]
    return e1_scenarios(seed) + e2_scenarios(seed) + e3_scenarios(seed) + e4_scenarios(seed) + e5_scenarios(seed)

