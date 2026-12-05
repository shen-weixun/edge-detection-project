"""Core data model and discrete-event offloading simulator.

The simulator is intentionally independent from the strategy implementations.
At a task arrival, the strategy sees an observation, returns one of three
actions, and the simulator schedules the resulting transmission/compute work
against the node's parallel service slots.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import copy
import math
from typing import Any, Callable, Iterable, Mapping, Optional

import numpy as np

try:
    import simpy
except ImportError:  # pragma: no cover - dependency installation boundary
    simpy = None

ACTIONS: tuple[str, ...] = ("local", "edge", "cloud")


@dataclass(frozen=True)
class Task:
    """A single inference/offloading request.

    ``deadline_ms`` is relative to ``arrival_ms``. Face tasks use metadata for
    capture/preprocessing and post-inference Cloud template work; raw images
    are never part of a task or a result row.
    """

    task_id: str
    arrival_ms: float
    input_size_bytes: int
    output_size_bytes: int
    compute_cycles: float
    deadline_ms: float
    priority: int = 1
    model_profile: str = "synthetic_face_login"
    user_id: Optional[str] = None
    embedding_dim: Optional[int] = None
    template_store: str = "cloud"
    metadata: Mapping[str, Any] = field(default_factory=dict)
    # Face-authentication tasks can use a different model pack at each
    # destination.  Generic tasks leave these mappings empty and retain the
    # historical single ``compute_cycles`` behaviour.
    endpoint_model_profiles: Mapping[str, str] = field(default_factory=dict)
    endpoint_compute_cycles: Mapping[str, float] = field(default_factory=dict)
    endpoint_input_sizes: Mapping[str, int] = field(default_factory=dict)
    endpoint_output_sizes: Mapping[str, int] = field(default_factory=dict)
    endpoint_database_ms: Mapping[str, float] = field(default_factory=dict)
    endpoint_model_quality: Mapping[str, float] = field(default_factory=dict)

    def model_profile_for(self, node_name: str) -> str:
        return str(self.endpoint_model_profiles.get(node_name, self.model_profile))

    def compute_cycles_for(self, node_name: str) -> float:
        return float(self.endpoint_compute_cycles.get(node_name, self.compute_cycles))

    def input_size_for(self, node_name: str) -> int:
        return int(self.endpoint_input_sizes.get(node_name, self.input_size_bytes))

    def output_size_for(self, node_name: str) -> int:
        return int(self.endpoint_output_sizes.get(node_name, self.output_size_bytes))

    def database_ms_for(self, node_name: str) -> float:
        return float(self.endpoint_database_ms.get(node_name, self.metadata.get("database_ms", 0.0)))

    def model_quality_for(self, node_name: str) -> float:
        return float(self.endpoint_model_quality.get(node_name, 1.0))

    @property
    def deadline_at_ms(self) -> float:
        return self.arrival_ms + self.deadline_ms


@dataclass(frozen=True)
class NodeConfig:
    name: str
    capacity_cycles_per_s: float
    max_parallel: int
    base_background_load: float
    bandwidth_mbps: float
    rtt_ms: float
    distance_km: float = 0.0
    packet_loss_rate: float = 0.0


@dataclass(frozen=True)
class NetworkCondition:
    bandwidth_mbps: float
    rtt_ms: float
    distance_km: float = 0.0
    packet_loss_rate: float = 0.0


@dataclass(frozen=True)
class NodeObservation:
    name: str
    cpu_util: float
    queue_length: int
    estimated_wait_ms: float
    bandwidth_mbps: float
    rtt_ms: float
    capacity_cycles_per_s: float
    state_age_ms: float = 0.0
    measurement_error: float = 0.0
    missing_fields: frozenset[str] = frozenset()
    packet_loss_rate: float = 0.0

    def value(self, field_name: str) -> float:
        if field_name in self.missing_fields:
            return 0.0
        return float(getattr(self, field_name))


@dataclass(frozen=True)
class Observation:
    now_ms: float
    task: Task
    nodes: Mapping[str, NodeObservation]
    source: str = "simulator"

    def vector(self) -> np.ndarray:
        """Return a stable numeric representation for DQN/DDQN.

        Values are normalized by conservative application-scale constants.  A
        missing-value mask is included for every node feature, so an unknown
        value is not silently confused with a measured zero.
        """

        task_values = [
            self.task.input_size_bytes / 1_000_000.0,
            self.task.output_size_bytes / 1_000_000.0,
            self.task.compute_cycles / 1_000_000_000.0,
            self.task.deadline_ms / 2_000.0,
            self.task.priority / 3.0,
        ]
        values: list[float] = task_values
        # The action changes the face model as well as the network/compute
        # destination.  Exposing these values is essential for a learned
        # policy: otherwise DQN/DDQN only sees the node capacity and cannot
        # distinguish buffalo_sc from buffalo_l inference cost.
        for node_name in ACTIONS:
            values.append(self.task.compute_cycles_for(node_name) / 2_000_000_000.0)
            values.append(self.task.model_quality_for(node_name))
        feature_specs = (
            ("cpu_util", 1.0),
            ("queue_length", 10.0),
            ("estimated_wait_ms", 1_000.0),
            ("bandwidth_mbps", 100.0),
            ("rtt_ms", 500.0),
            ("capacity_cycles_per_s", 20_000_000_000.0),
            ("state_age_ms", 1_000.0),
            ("measurement_error", 1.0),
            ("packet_loss_rate", 1.0),
        )
        for node_name in ACTIONS:
            node = self.nodes[node_name]
            for field_name, scale in feature_specs:
                values.append(node.value(field_name) / scale)
                values.append(1.0 if field_name in node.missing_fields else 0.0)
        return np.asarray(values, dtype=np.float32)


@dataclass(frozen=True)
class Decision:
    action: str
    decision_time_ms: float = 0.0
    reason: str = ""
    raw_output: Optional[str] = None

    def __post_init__(self) -> None:
        if self.action not in ACTIONS:
            raise ValueError(f"Unknown action {self.action!r}; expected one of {ACTIONS}")


@dataclass(frozen=True)
class TaskOutcome:
    task_id: str
    chosen_node: str
    arrival_ms: float
    decision_end_ms: float
    transfer_start_ms: float
    transfer_ms: float
    compute_start_ms: float
    queue_wait_ms: float
    compute_ms: float
    completion_ms: float
    end_to_end_ms: float
    deadline_at_ms: float
    deadline_met: bool
    success: bool
    decision_time_ms: float
    reward: float
    failure_reason: str = ""
    decision_reason: str = ""
    post_inference_ms: float = 0.0
    model_profile: str = ""
    model_compute_cycles: float = 0.0
    model_quality: float = 1.0


@dataclass(frozen=True)
class ObservationPerturbation:
    state_age_ms: float = 0.0
    relative_error: float = 0.0
    missing_fields: frozenset[str] = frozenset()


class EnvironmentProfile:
    """Time-varying background/network profile.

    Callables return values at absolute simulation time.  Static and trace
    profiles in ``workloads.py`` implement this interface.
    """

    def background_load(self, node: NodeConfig, time_ms: float) -> float:
        return node.base_background_load

    def network(self, node: NodeConfig, time_ms: float) -> NetworkCondition:
        return NetworkCondition(node.bandwidth_mbps, node.rtt_ms, node.distance_km, node.packet_loss_rate)

    def capacity_cycles_per_s(self, node: NodeConfig, time_ms: float) -> float:
        return node.capacity_cycles_per_s


class _NodeRuntime:
    def __init__(self, config: NodeConfig) -> None:
        self.config = config
        self.slot_available_at = [0.0 for _ in range(config.max_parallel)]
        self.scheduled: list[tuple[float, float]] = []

    def copy(self) -> _NodeRuntime:
        cloned = _NodeRuntime(self.config)
        cloned.slot_available_at = list(self.slot_available_at)
        cloned.scheduled = list(self.scheduled)
        return cloned

    def cleanup(self, now_ms: float) -> None:
        self.scheduled = [(s, e) for s, e in self.scheduled if e >= now_ms]

    def active_count(self, now_ms: float) -> int:
        return sum(start <= now_ms < end for start, end in self.scheduled)

    def queue_length(self, now_ms: float) -> int:
        return sum(start > now_ms for start, _ in self.scheduled)

    def estimated_wait_ms(self, now_ms: float) -> float:
        return max(0.0, min(self.slot_available_at) - now_ms)

    def reserve(self, ready_at_ms: float, compute_ms: float) -> tuple[float, float, float]:
        slot_index = min(range(len(self.slot_available_at)), key=self.slot_available_at.__getitem__)
        compute_start = max(ready_at_ms, self.slot_available_at[slot_index])
        completion = compute_start + compute_ms
        queue_wait = max(0.0, compute_start - ready_at_ms)
        self.slot_available_at[slot_index] = completion
        self.scheduled.append((compute_start, completion))
        return compute_start, completion, queue_wait


class OffloadingSimulator:
    """Hybrid discrete-event simulator for three complete execution nodes."""

    def __init__(
        self,
        nodes: Iterable[NodeConfig],
        profile: Optional[EnvironmentProfile] = None,
        deadline_penalty: float = 5.0,
        failure_penalty: float = 20.0,
        perturbation: Optional[ObservationPerturbation] = None,
        seed: int = 0,
    ) -> None:
        node_list = list(nodes)
        self.nodes = {node.name: node for node in node_list}
        missing = set(ACTIONS) - set(self.nodes)
        if missing:
            raise ValueError(f"Missing node configurations: {sorted(missing)}")
        self.profile = profile or EnvironmentProfile()
        self.deadline_penalty = deadline_penalty
        self.failure_penalty = failure_penalty
        self.perturbation = perturbation or ObservationPerturbation()
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self._runtimes: dict[str, _NodeRuntime] = {}
        self._simpy_env = None
        self._simpy_resources: dict[str, Any] = {}
        self.reset()

    def reset(self) -> None:
        self._runtimes = {name: _NodeRuntime(config) for name, config in self.nodes.items()}
        if simpy is not None:
            self._simpy_env = simpy.Environment()
            self._simpy_resources = {
                name: simpy.Resource(self._simpy_env, capacity=config.max_parallel)
                for name, config in self.nodes.items()
            }
        else:
            self._simpy_env = None
            self._simpy_resources = {}

    def clone(self) -> OffloadingSimulator:
        cloned = copy.copy(self)
        cloned.rng = np.random.default_rng(self.seed)
        cloned._runtimes = {name: runtime.copy() for name, runtime in self._runtimes.items()}
        # Analytical previews clone only the shadow schedule. A preview must
        # never share live SimPy resources with the running simulator.
        if simpy is not None:
            cloned._simpy_env = simpy.Environment()
            cloned._simpy_resources = {
                name: simpy.Resource(cloned._simpy_env, capacity=config.max_parallel)
                for name, config in cloned.nodes.items()
            }
        return cloned

    def _true_node_observation(self, name: str, now_ms: float) -> NodeObservation:
        node = self.nodes[name]
        runtime = self._runtimes[name]
        runtime.cleanup(now_ms)
        background = float(np.clip(self.profile.background_load(node, now_ms), 0.0, 0.99))
        active = runtime.active_count(now_ms)
        cpu = float(np.clip(background + active / max(1, node.max_parallel), 0.0, 1.0))
        network = self.profile.network(node, now_ms)
        capacity = self.profile.capacity_cycles_per_s(node, now_ms)
        return NodeObservation(
            name=name,
            cpu_util=cpu,
            queue_length=runtime.queue_length(now_ms),
            estimated_wait_ms=runtime.estimated_wait_ms(now_ms),
            bandwidth_mbps=max(0.0, network.bandwidth_mbps),
            rtt_ms=max(0.0, network.rtt_ms),
            capacity_cycles_per_s=max(0.0, capacity),
            packet_loss_rate=max(0.0, min(1.0, network.packet_loss_rate)),
        )

    def observe(
        self,
        task: Task,
        now_ms: Optional[float] = None,
        perturbation: Optional[ObservationPerturbation] = None,
    ) -> Observation:
        now = task.arrival_ms if now_ms is None else now_ms
        p = perturbation or self.perturbation
        source_time = max(0.0, now - p.state_age_ms)
        result: dict[str, NodeObservation] = {}
        for name in ACTIONS:
            base = self._true_node_observation(name, source_time)
            values = {
                "cpu_util": base.cpu_util,
                "queue_length": float(base.queue_length),
                "estimated_wait_ms": base.estimated_wait_ms,
                "bandwidth_mbps": base.bandwidth_mbps,
                "rtt_ms": base.rtt_ms,
                "capacity_cycles_per_s": base.capacity_cycles_per_s,
                "packet_loss_rate": base.packet_loss_rate,
            }
            if p.relative_error:
                for field_name in values:
                    noise = self.rng.uniform(-p.relative_error, p.relative_error)
                    values[field_name] *= 1.0 + noise
            values["cpu_util"] = float(np.clip(values["cpu_util"], 0.0, 1.0))
            values["queue_length"] = max(0.0, values["queue_length"])
            values["bandwidth_mbps"] = max(0.0, values["bandwidth_mbps"])
            values["rtt_ms"] = max(0.0, values["rtt_ms"])
            values["packet_loss_rate"] = float(np.clip(values["packet_loss_rate"], 0.0, 1.0))
            # A missing feature must not leak its true value through direct
            # dataclass attribute access in a strategy. The mask remains in
            # the observation so learned policies can distinguish missing
            # from measured zero.
            for field_name in p.missing_fields:
                if field_name in values:
                    values[field_name] = 0.0
            result[name] = NodeObservation(
                name=name,
                cpu_util=values["cpu_util"],
                queue_length=int(round(values["queue_length"])),
                estimated_wait_ms=max(0.0, values["estimated_wait_ms"]),
                bandwidth_mbps=values["bandwidth_mbps"],
                rtt_ms=values["rtt_ms"],
                capacity_cycles_per_s=max(0.0, values["capacity_cycles_per_s"]),
                state_age_ms=p.state_age_ms,
                measurement_error=p.relative_error,
                missing_fields=p.missing_fields,
                packet_loss_rate=values["packet_loss_rate"],
            )
        return Observation(now_ms=now, task=task, nodes=result)

    @staticmethod
    def _transfer_ms(task: Task, node: NodeObservation) -> float:
        if node.name == "local":
            return 0.0
        if node.bandwidth_mbps <= 0:
            return math.inf
        total_bits = (task.input_size_for(node.name) + task.output_size_for(node.name)) * 8
        expected_retransmission_multiplier = 1.0 / max(1e-9, 1.0 - min(0.99, node.packet_loss_rate))
        return node.rtt_ms + total_bits / (node.bandwidth_mbps * 1_000_000.0) * 1_000.0 * expected_retransmission_multiplier

    @staticmethod
    def _metadata_float(task: Task, key: str, default: float = 0.0) -> float:
        try:
            return float(task.metadata.get(key, default))
        except (TypeError, ValueError):
            return default

    def _post_inference_ms(self, task: Task, node_name: str, time_ms: float) -> float:
        """Model Cloud template search/write after embedding inference."""

        if task.metadata.get("application") != "face":
            return 0.0
        database_ms = task.database_ms_for(node_name)
        response_ms = self._metadata_float(task, "response_ms", 0.0)
        # During a controlled offline/cache experiment, Local or Edge may
        # verify against a replicated template without waiting for Cloud.
        # Registration is then marked pending by the task metadata and its
        # synchronization cost is measured separately by the report.
        offline_cache = bool(task.metadata.get("offline_registry_available", False))
        if task.template_store == "cloud" and node_name != "cloud" and not offline_cache:
            cloud = self._true_node_observation("cloud", time_ms)
            payload_bytes = task.output_size_for(node_name)
            if cloud.bandwidth_mbps <= 0.0:
                return math.inf
            retransmission_multiplier = 1.0 / max(1e-9, 1.0 - min(0.99, cloud.packet_loss_rate))
            database_ms += cloud.rtt_ms + payload_bytes * 8 / (cloud.bandwidth_mbps * 1_000_000.0) * 1_000.0 * retransmission_multiplier
        return database_ms + response_ms

    def _compute_ms(self, task: Task, node_name: str, time_ms: float) -> float:
        node = self.nodes[node_name]
        background = float(np.clip(self.profile.background_load(node, time_ms), 0.0, 0.99))
        capacity = max(1.0, self.profile.capacity_cycles_per_s(node, time_ms))
        effective_capacity = capacity * max(0.01, 1.0 - background)
        return task.compute_cycles_for(node_name) / effective_capacity * 1_000.0

    def preview(self, task: Task, action: str, decision_time_ms: float = 0.0) -> TaskOutcome:
        """Predict an outcome without mutating queues."""
        if action not in ACTIONS:
            raise ValueError(action)
        cloned = self.clone()
        return cloned.apply(task, Decision(action, decision_time_ms), mutate=True)

    def apply(
        self,
        task: Task,
        decision: Decision | str,
        mutate: bool = True,
    ) -> TaskOutcome:
        if isinstance(decision, str):
            decision = Decision(decision)
        if decision.action not in ACTIONS:
            raise ValueError(decision.action)
        target = self if mutate else self.clone()
        now = task.arrival_ms
        capture_ms = target._metadata_float(task, "capture_preprocess_ms", 0.0)
        decision_start = now + capture_ms
        decision_end = decision_start + max(0.0, decision.decision_time_ms)
        node_observation = target._true_node_observation(decision.action, now)
        transfer_ms = target._transfer_ms(task, node_observation)
        if not math.isfinite(transfer_ms):
            reward = -target.failure_penalty
            return TaskOutcome(
                task_id=task.task_id,
                chosen_node=decision.action,
                arrival_ms=now,
                decision_end_ms=decision_end,
                transfer_start_ms=decision_end,
                transfer_ms=math.inf,
                compute_start_ms=math.inf,
                queue_wait_ms=math.inf,
                compute_ms=math.inf,
                completion_ms=math.inf,
                end_to_end_ms=math.inf,
                deadline_at_ms=task.deadline_at_ms,
                deadline_met=False,
                success=False,
                decision_time_ms=decision.decision_time_ms,
                reward=reward,
                failure_reason="unavailable_network",
                decision_reason=decision.reason,
                model_profile=task.model_profile_for(decision.action),
                model_compute_cycles=task.compute_cycles_for(decision.action),
                model_quality=task.model_quality_for(decision.action),
            )
        transfer_start = decision_end
        ready_at = transfer_start + transfer_ms
        compute_ms = target._compute_ms(task, decision.action, ready_at)
        compute_start, completion, queue_wait = target._runtimes[decision.action].reserve(ready_at, compute_ms)
        post_inference_ms = target._post_inference_ms(task, decision.action, completion)
        if not math.isfinite(post_inference_ms):
            return TaskOutcome(
                task_id=task.task_id,
                chosen_node=decision.action,
                arrival_ms=now,
                decision_end_ms=decision_end,
                transfer_start_ms=transfer_start,
                transfer_ms=transfer_ms,
                compute_start_ms=compute_start,
                queue_wait_ms=queue_wait,
                compute_ms=compute_ms,
                completion_ms=math.inf,
                end_to_end_ms=math.inf,
                deadline_at_ms=task.deadline_at_ms,
                deadline_met=False,
                success=False,
                decision_time_ms=decision.decision_time_ms,
                reward=-target.failure_penalty,
                failure_reason="template_store_unavailable",
                decision_reason=decision.reason,
                post_inference_ms=post_inference_ms,
                model_profile=task.model_profile_for(decision.action),
                model_compute_cycles=task.compute_cycles_for(decision.action),
                model_quality=task.model_quality_for(decision.action),
            )
        completion_with_post = completion + post_inference_ms
        end_to_end = completion_with_post - now
        deadline_met = completion_with_post <= task.deadline_at_ms
        reward = -end_to_end / 1_000.0
        if not deadline_met:
            reward -= target.deadline_penalty
        return TaskOutcome(
            task_id=task.task_id,
            chosen_node=decision.action,
            arrival_ms=now,
            decision_end_ms=decision_end,
            transfer_start_ms=transfer_start,
            transfer_ms=transfer_ms,
            compute_start_ms=compute_start,
            queue_wait_ms=queue_wait,
            compute_ms=compute_ms,
            completion_ms=completion,
            end_to_end_ms=end_to_end,
            deadline_at_ms=task.deadline_at_ms,
            deadline_met=deadline_met,
            success=True,
            decision_time_ms=decision.decision_time_ms,
            reward=reward,
            decision_reason=decision.reason,
            post_inference_ms=post_inference_ms,
            model_profile=task.model_profile_for(decision.action),
            model_compute_cycles=task.compute_cycles_for(decision.action),
            model_quality=task.model_quality_for(decision.action),
        )

    def run(
        self,
        tasks: Iterable[Task],
        strategy: Any,
        perturbation: Optional[ObservationPerturbation] = None,
    ) -> list[TaskOutcome]:
        self.reset()
        outcomes: dict[str, TaskOutcome] = {}
        task_list = sorted(tasks, key=lambda item: (item.arrival_ms, item.task_id))
        if hasattr(strategy, "reset"):
            strategy.reset()

        if simpy is None:
            # Keep a dependency-light fallback for environments that import
            # the package before installing requirements.txt.
            ordered: list[TaskOutcome] = []
            for index, task in enumerate(task_list):
                obs = self.observe(task, perturbation=perturbation)
                if hasattr(strategy, "set_context"):
                    strategy.set_context(self, task_list, index)
                ordered.append(self.apply(task, strategy.choose(obs)))
            return ordered

        def task_process(index: int, task: Task):
            wait_until_arrival = max(0.0, task.arrival_ms - self._simpy_env.now)
            if wait_until_arrival:
                yield self._simpy_env.timeout(wait_until_arrival)
            observation = self.observe(task, now_ms=task.arrival_ms, perturbation=perturbation)
            if hasattr(strategy, "set_context"):
                strategy.set_context(self, task_list, index)
            decision = strategy.choose(observation)

            # Reserve the shadow schedule immediately. This makes later
            # decisions see the queue created by this request, while SimPy
            # executes the real event ordering below.
            planned = self.apply(task, decision)
            if not planned.success:
                outcomes[task.task_id] = planned
                return

            capture_delay = max(0.0, self._metadata_float(task, "capture_preprocess_ms", 0.0))
            if capture_delay:
                yield self._simpy_env.timeout(capture_delay)
            decision_delay = max(0.0, decision.decision_time_ms)
            if decision_delay:
                yield self._simpy_env.timeout(decision_delay)
            if planned.transfer_ms:
                yield self._simpy_env.timeout(planned.transfer_ms)
            request_at = self._simpy_env.now
            resource = self._simpy_resources[decision.action]
            with resource.request() as request:
                yield request
                compute_start = self._simpy_env.now
                queue_wait = max(0.0, compute_start - request_at)
                yield self._simpy_env.timeout(planned.compute_ms)
                if planned.post_inference_ms:
                    yield self._simpy_env.timeout(planned.post_inference_ms)
                completion = self._simpy_env.now
            end_to_end = completion - task.arrival_ms
            deadline_met = completion <= task.deadline_at_ms
            reward = -end_to_end / 1_000.0
            if not deadline_met:
                reward -= self.deadline_penalty
            outcomes[task.task_id] = TaskOutcome(
                task_id=task.task_id,
                chosen_node=decision.action,
                arrival_ms=task.arrival_ms,
                decision_end_ms=task.arrival_ms + capture_delay + decision_delay,
                transfer_start_ms=task.arrival_ms + capture_delay + decision_delay,
                transfer_ms=planned.transfer_ms,
                compute_start_ms=compute_start,
                queue_wait_ms=queue_wait,
                compute_ms=planned.compute_ms,
                completion_ms=completion,
                end_to_end_ms=end_to_end,
                deadline_at_ms=task.deadline_at_ms,
                deadline_met=deadline_met,
                success=True,
                decision_time_ms=decision.decision_time_ms,
                reward=reward,
                decision_reason=decision.reason,
                post_inference_ms=planned.post_inference_ms,
                model_profile=planned.model_profile,
                model_compute_cycles=planned.model_compute_cycles,
                model_quality=planned.model_quality,
            )

        for index, task in enumerate(task_list):
            self._simpy_env.process(task_process(index, task))
        self._simpy_env.run()
        return [outcomes[task.task_id] for task in task_list]

