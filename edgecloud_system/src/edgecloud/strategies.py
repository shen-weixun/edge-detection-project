"""Formal strategies plus optional research baselines and adapters."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
import re
import time
from typing import Any, Optional, Protocol
from urllib import request as urllib_request
from urllib.error import URLError, HTTPError

from .core import ACTIONS, Decision, Observation, OffloadingSimulator


DEFAULT_DECISION_TIME_MS = {
    "local": 0.01,
    "edge": 0.01,
    "cloud": 0.01,
    "rule": 0.05,
    "state": 0.10,
    "dqn": 0.25,
    "ddqn": 0.25,
    "api": 180.0,
    "greedy_oracle": 0.0,
    "offline_oracle": 0.0,
}


class Strategy(Protocol):
    name: str

    def choose(self, observation: Observation) -> Decision:
        ...


@dataclass
class FixedStrategy:
    name: str
    action: str
    decision_time_ms: float = 0.01

    def choose(self, observation: Observation) -> Decision:
        return Decision(self.action, self.decision_time_ms, reason=f"fixed_{self.action}")

    def reset(self) -> None:
        return None


@dataclass
class RuleConfig:
    local_cpu_max: float = 0.65
    edge_cpu_max: float = 0.75
    cloud_cpu_max: float = 0.85
    edge_queue_max: int = 3
    cloud_queue_max: int = 8
    edge_bandwidth_min_mbps: float = 8.0
    cloud_bandwidth_min_mbps: float = 5.0
    edge_rtt_max_ms: float = 80.0
    cloud_rtt_max_ms: float = 250.0
    fallback_order: tuple[str, ...] = ("edge", "local", "cloud")


class RuleStrategy:
    name = "rule"

    def __init__(self, config: Optional[RuleConfig] = None, decision_time_ms: float = 0.05) -> None:
        self.config = config or RuleConfig()
        self.decision_time_ms = decision_time_ms

    def choose(self, observation: Observation) -> Decision:
        cfg = self.config
        local = observation.nodes["local"]
        edge = observation.nodes["edge"]
        cloud = observation.nodes["cloud"]
        if local.cpu_util <= cfg.local_cpu_max and local.queue_length <= 1:
            return Decision("local", self.decision_time_ms, "local_threshold_pass")
        if (
            edge.cpu_util <= cfg.edge_cpu_max
            and edge.queue_length <= cfg.edge_queue_max
            and edge.bandwidth_mbps >= cfg.edge_bandwidth_min_mbps
            and edge.rtt_ms <= cfg.edge_rtt_max_ms
        ):
            return Decision("edge", self.decision_time_ms, "edge_threshold_pass")
        if (
            cloud.cpu_util <= cfg.cloud_cpu_max
            and cloud.queue_length <= cfg.cloud_queue_max
            and cloud.bandwidth_mbps >= cfg.cloud_bandwidth_min_mbps
            and cloud.rtt_ms <= cfg.cloud_rtt_max_ms
        ):
            return Decision("cloud", self.decision_time_ms, "cloud_threshold_pass")
        for action in cfg.fallback_order:
            node = observation.nodes[action]
            if action == "local" or node.bandwidth_mbps > 0:
                return Decision(action, self.decision_time_ms, "fixed_fallback_order")
        return Decision("local", self.decision_time_ms, "last_resort_local")

    def reset(self) -> None:
        return None


def estimate_latency_ms(observation: Observation, action: str) -> float:
    """Estimate completion time from an observed state.

    This is the explicit State baseline. It uses only the current observation;
    it does not use future arrivals, hidden true state, or learned parameters.
    """
    node = observation.nodes[action]
    task = observation.task
    if action != "local":
        if node.bandwidth_mbps <= 0:
            return float("inf")
        retransmission_multiplier = 1.0 / max(1e-9, 1.0 - min(0.99, node.packet_loss_rate))
        transfer = node.rtt_ms + (
            (task.input_size_for(action) + task.output_size_for(action)) * 8
            / (node.bandwidth_mbps * 1_000_000.0)
            * 1_000.0
        ) * retransmission_multiplier
    else:
        transfer = 0.0
    capacity = max(1.0, node.capacity_cycles_per_s)
    available_fraction = max(0.01, 1.0 - min(0.99, node.cpu_util))
    compute = task.compute_cycles_for(action) / (capacity * available_fraction) * 1_000.0
    return node.estimated_wait_ms + transfer + compute


class StateCostStrategy:
    name = "state"

    def __init__(self, decision_time_ms: float = 0.10) -> None:
        self.decision_time_ms = decision_time_ms

    def choose(self, observation: Observation) -> Decision:
        estimates = {action: estimate_latency_ms(observation, action) for action in ACTIONS}
        feasible = {
            action: value
            for action, value in estimates.items()
            if value <= observation.task.deadline_ms
        }
        pool = feasible or estimates
        action = min(pool, key=pool.get)
        return Decision(
            action,
            self.decision_time_ms,
            reason=f"estimated_latency_ms={estimates[action]:.3f}",
        )

    def reset(self) -> None:
        return None


class GreedyOracleStrategy(StateCostStrategy):
    """Single-step reference that sees a clean observation.

    The runner binds a simulator and replaces the noisy observation with a
    clean one before calling this strategy. It is emitted in the formal CSV as
    an analytical reference, but it is not deployable because a real system
    does not know the true completion time of every candidate node.
    """

    name = "greedy_oracle"

    def __init__(self, simulator: Optional[OffloadingSimulator] = None) -> None:
        super().__init__(decision_time_ms=0.0)
        self.simulator = simulator

    def set_context(self, simulator: OffloadingSimulator, tasks: list[Any], index: int) -> None:
        self.simulator = simulator

    def choose(self, observation: Observation) -> Decision:
        if self.simulator is None:
            return super().choose(observation)
        task = observation.task
        predicted = {
            action: self.simulator.preview(task, action, 0.0)
            for action in ACTIONS
        }
        action = min(predicted, key=lambda item: predicted[item].end_to_end_ms)
        return Decision(action, 0.0, "minimum_true_single_step_completion")


class OfflineOracleStrategy(GreedyOracleStrategy):
    """Small-horizon offline reference using the complete future task list.

    This is intentionally optional and analytical. It recursively evaluates
    all three actions for a short horizon, so it should not be used for a
    production workload or presented as a deployable strategy.
    """

    name = "offline_oracle"

    def __init__(self, horizon: int = 4) -> None:
        super().__init__(None)
        self.horizon = max(1, horizon)
        self.tasks: list[Any] = []
        self.index = 0

    def set_context(self, simulator: OffloadingSimulator, tasks: list[Any], index: int) -> None:
        self.simulator = simulator
        self.tasks = tasks
        self.index = index

    def _search(self, simulator: OffloadingSimulator, tasks: list[Any], depth: int) -> tuple[float, str]:
        if not tasks or depth <= 0:
            return 0.0, "local"
        task = tasks[0]
        best_cost = float("inf")
        best_action = "local"
        for action in ACTIONS:
            branch = simulator.clone()
            outcome = branch.apply(task, Decision(action, 0.0, "offline_oracle"))
            cost = outcome.end_to_end_ms / 1_000.0
            if not outcome.deadline_met:
                cost += branch.deadline_penalty
            future_cost, _ = self._search(branch, tasks[1:], depth - 1)
            if cost + future_cost < best_cost:
                best_cost = cost + future_cost
                best_action = action
        return best_cost, best_action

    def choose(self, observation: Observation) -> Decision:
        if self.simulator is None:
            return super().choose(observation)
        _, action = self._search(
            self.simulator.clone(),
            self.tasks[self.index : self.index + self.horizon],
            self.horizon,
        )
        return Decision(action, 0.0, f"offline_horizon={self.horizon}")


class LlamaClient(Protocol):
    def complete(self, prompt: str) -> tuple[str, float]:
        """Return raw model text and measured/simulated latency in ms."""
        ...


class MockLlamaClient:
    def __init__(self, simulated_latency_ms: float = 180.0) -> None:
        self.simulated_latency_ms = simulated_latency_ms

    def complete(self, prompt: str) -> tuple[str, float]:
        payload = json.loads(prompt)
        nodes = payload["nodes"]
        # The mock intentionally behaves as a deterministic black box. It is
        # not used as the State baseline; only its serialized input/output
        # contract is shared with the real Llama adapter.
        candidates = []
        for action, node in nodes.items():
            if action != "local" and node["bandwidth_mbps"] <= 0:
                continue
            rough = node["estimated_wait_ms"] + node["rtt_ms"]
            candidates.append((rough, action))
        action = min(candidates)[1] if candidates else "local"
        return json.dumps({"action": action, "reason": "mock_black_box"}), self.simulated_latency_ms


class OpenAICompatibleLlamaClient:
    """Minimal stdlib-only adapter for an external OpenAI-compatible endpoint."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str,
        timeout_s: float = 8.0,
        max_tokens: int = 80,
    ) -> None:
        if not base_url:
            raise ValueError("base_url is required for the external Llama API")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_s = timeout_s
        self.max_tokens = max_tokens

    def complete(self, prompt: str) -> tuple[str, float]:
        if not self.api_key:
            raise RuntimeError(
                "Missing API key; set the environment variable configured by api_key_env"
            )
        body = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Choose exactly one action: local, edge, or cloud. "
                        "Return JSON with keys action and reason."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": 0,
            "max_tokens": self.max_tokens,
        }
        data = json.dumps(body).encode("utf-8")
        req = urllib_request.Request(
            self.base_url + "/chat/completions",
            data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        started = time.perf_counter()
        try:
            with urllib_request.urlopen(req, timeout=self.timeout_s) as response:
                decoded = json.loads(response.read().decode("utf-8"))
        except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Llama API request failed: {exc}") from exc
        elapsed_ms = (time.perf_counter() - started) * 1_000.0
        content = decoded["choices"][0]["message"]["content"]
        return str(content), elapsed_ms


class LlamaApiStrategy:
    name = "api"

    def __init__(
        self,
        client: LlamaClient,
        fallback: Optional[StateCostStrategy] = None,
        min_decision_time_ms: float = 0.0,
    ) -> None:
        self.client = client
        self.fallback = fallback or StateCostStrategy()
        self.min_decision_time_ms = min_decision_time_ms
        self.last_error: Optional[str] = None

    @staticmethod
    def _prompt_payload(observation: Observation) -> str:
        payload = {
            "task": {
                "input_size_bytes": observation.task.input_size_bytes,
                "output_size_bytes": observation.task.output_size_bytes,
                "compute_cycles_by_node": {
                    action: observation.task.compute_cycles_for(action)
                    for action in ACTIONS
                },
                "deadline_ms": observation.task.deadline_ms,
                "priority": observation.task.priority,
                "model_profile": observation.task.model_profile,
                "model_profile_by_node": {
                    action: observation.task.model_profile_for(action)
                    for action in ACTIONS
                },
            },
            "nodes": {
                name: {
                    "cpu_util": node.cpu_util,
                    "queue_length": node.queue_length,
                    "estimated_wait_ms": node.estimated_wait_ms,
                    "bandwidth_mbps": node.bandwidth_mbps,
                    "rtt_ms": node.rtt_ms,
                    "capacity_cycles_per_s": node.capacity_cycles_per_s,
                    "state_age_ms": node.state_age_ms,
                    "missing_fields": sorted(node.missing_fields),
                }
                for name, node in observation.nodes.items()
            },
        }
        return json.dumps(payload, separators=(",", ":"), sort_keys=True)

    @staticmethod
    def _parse_action(text: str) -> tuple[str, str]:
        candidate = text.strip()
        try:
            parsed = json.loads(candidate)
            action = str(parsed.get("action", "")).lower()
            reason = str(parsed.get("reason", "llama_api"))
        except json.JSONDecodeError:
            match = re.search(r"\b(local|edge|cloud)\b", candidate.lower())
            action = match.group(1) if match else ""
            reason = "unstructured_llama_output"
        if action not in ACTIONS:
            raise ValueError(f"Invalid API action: {action!r}")
        return action, reason

    def choose(self, observation: Observation) -> Decision:
        prompt = self._prompt_payload(observation)
        started = time.perf_counter()
        try:
            raw, measured_ms = self.client.complete(prompt)
            action, reason = self._parse_action(raw)
            decision_time = max(self.min_decision_time_ms, measured_ms)
            self.last_error = None
            return Decision(action, decision_time, reason, raw_output=raw)
        except Exception as exc:  # API is an external failure boundary.
            self.last_error = str(exc)
            elapsed_ms = (time.perf_counter() - started) * 1_000.0
            fallback = self.fallback.choose(observation)
            return Decision(
                fallback.action,
                max(self.min_decision_time_ms, elapsed_ms, fallback.decision_time_ms),
                reason=f"api_fallback:{type(exc).__name__}",
            )

    def reset(self) -> None:
        self.last_error = None


def build_api_strategy(config: dict[str, Any]) -> LlamaApiStrategy:
    api = config.get("api", config)
    backend = api.get("backend", "mock")
    if backend == "mock":
        client: LlamaClient = MockLlamaClient(float(api.get("simulated_latency_ms", 180.0)))
    elif backend in {"openai_compatible", "llama_api"}:
        key_env = str(api.get("api_key_env", "EDGE_CLOUD_LLM_API_KEY"))
        key = os.environ.get(key_env, "")
        client = OpenAICompatibleLlamaClient(
            base_url=str(api.get("base_url", "")),
            model=str(api.get("model", "llama-3.1-8b-instruct")),
            api_key=key,
            timeout_s=float(api.get("timeout_s", 8.0)),
            max_tokens=int(api.get("max_tokens", 80)),
        )
    else:
        raise ValueError(f"Unsupported API backend: {backend}")
    return LlamaApiStrategy(client, min_decision_time_ms=float(api.get("simulated_latency_ms", 0.0)))

