"""Adapters for pinned open-source offloading references.

The experiment harness owns the three-action contract (local/edge/cloud).
This module keeps that contract stable while calling selected components from
the checked-out reference projects under ``references/opensource``.

The reference repositories are deliberately loaded lazily and are never
modified by this project.  That makes the provenance explicit and allows the
formal eight-strategy comparison to remain reproducible when optional
reference dependencies are absent.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Optional
from urllib import request as urllib_request
from urllib.error import HTTPError, URLError

from .core import ACTIONS, Decision, Observation
from .strategies import StateCostStrategy, estimate_latency_ms


REPO_ROOT = Path(__file__).resolve().parents[2]

OPEN_SOURCE_REFERENCES = {
    "futurellm-mec": {
        "url": "https://github.com/URL78/futurellm-mec",
        "commit": "845d2285b03122cb1f8a77f8901ea43c1ed49a48",
        "license": "MIT",
        "role": "PromptBuilder and DecisionDecoder adapter",
    },
    "smart-edgeoffload": {
        "url": "https://github.com/arpitap10/smart-edgeoffload",
        "commit": "ef0ee3798c148af85cbb99f7584f0fc73001f0fd",
        "license": "not declared at checkout root",
        "role": "local-only DecisionEngine and CongestionPredictor adapter",
    },
    "STEROCEN": {
        "url": "https://github.com/gcoUVa/STEROCEN",
        "commit": "b90d8dc3f147ae2fdca5e177732cec64b89fc895",
        "license": "GPL-3.0",
        "role": "four-layer simulator reference",
    },
    "EdgeCloudSim": {
        "url": "https://github.com/CagataySonmez/EdgeCloudSim",
        "commit": "83969dd15ad1b09bd6ca1b5d0bc84ae4670cd844",
        "license": "GPL-3.0",
        "role": "Java/CloudSim capacity and network reference",
    },
    "PipelineScheduler": {
        "url": "https://github.com/tungngreen/PipelineScheduler",
        "commit": "855c6b45b087ca201d8b043eebe01dce750e5f71",
        "license": "MIT",
        "role": "future black-box video pipeline reference",
    },
}


def _repo_path(config: dict[str, Any], key: str, default_name: str) -> Path:
    value = config.get("repo_path")
    path = Path(value) if value else REPO_ROOT / "references" / "opensource" / default_name
    if not path.is_absolute():
        path = REPO_ROOT / path
    if not path.exists():
        raise FileNotFoundError(f"Open-source reference checkout not found: {path}")
    return path


def _load_symbol(path: Path, relative_file: str, symbol: str, module_name: str) -> Any:
    """Load one unmodified reference file without adding its package globally."""

    source = path / relative_file
    if not source.exists():
        raise FileNotFoundError(f"Reference entry point not found: {source}")
    spec = importlib.util.spec_from_file_location(module_name, source)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load reference module: {source}")
    module = importlib.util.module_from_spec(spec)
    # dataclasses and other reflection-heavy standard-library features expect
    # the module to be visible during execution of the module body.
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    try:
        return getattr(module, symbol)
    except AttributeError as exc:
        raise ImportError(f"Reference module {source} has no symbol {symbol}") from exc


class FutureLlamaMockClient:
    """Deterministic black-box client for the futurellm-mec adapter.

    This is intentionally not the formal API strategy.  It exists so the
    external prompt/decoder path can be evaluated without credentials or
    network access.  It chooses the server with the shortest textual wait.
    """

    def __init__(self, simulated_latency_ms: float = 180.0) -> None:
        self.simulated_latency_ms = float(simulated_latency_ms)

    def complete(self, prompt: str) -> tuple[str, float]:
        candidates = [
            (float(wait), int(server))
            for server, wait in re.findall(r"Server\s+(\d+):.*?wait=([0-9.]+)ms", prompt)
        ]
        action = min(candidates)[1] if candidates else 1
        return json.dumps({"server": action, "reason": "futurellm_reference_mock"}), self.simulated_latency_ms


class OpenAICompatibleFutureLlamaClient:
    """OpenAI-compatible text client using futurellm-mec's integer protocol."""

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
                        "Choose one integer server action only: 0 local, 1 edge, "
                        "2 cloud. Return JSON with keys server and reason."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": 0,
            "max_tokens": self.max_tokens,
        }
        request_data = json.dumps(body).encode("utf-8")
        request = urllib_request.Request(
            self.base_url + "/chat/completions",
            data=request_data,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        started = time.perf_counter()
        try:
            with urllib_request.urlopen(request, timeout=self.timeout_s) as response:
                decoded = json.loads(response.read().decode("utf-8"))
        except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"futurellm-mec Llama request failed: {exc}") from exc
        elapsed_ms = (time.perf_counter() - started) * 1_000.0
        return str(decoded["choices"][0]["message"]["content"]), elapsed_ms


def _futurellm_state(observation: Observation) -> dict[str, Any]:
    """Translate our observation into futurellm-mec's documented state shape."""

    servers = []
    for server_id, action in ((1, "edge"), (2, "cloud")):
        node = observation.nodes[action]
        max_queue = max(1, node.queue_length + 4 * max(1, int(node.capacity_cycles_per_s / 1e9)))
        servers.append(
            {
                "server_id": server_id,
                "queue_length": int(node.queue_length),
                "max_queue_length": max_queue,
                "estimated_wait_ms": float(node.estimated_wait_ms),
                "cpu_speed_ghz": float(node.capacity_cycles_per_s / 1e9),
                "utilisation": float(node.cpu_util),
            }
        )
    edge = observation.nodes["edge"]
    return {
        "servers": servers,
        "device": {
            "local_cpu_available": max(0.0, 1.0 - observation.nodes["local"].cpu_util),
            "battery_level": 1.0,
            "local_wait_ms": float(observation.nodes["local"].estimated_wait_ms),
        },
        "channel": {
            "channel_quality": min(1.0, max(0.0, edge.bandwidth_mbps / 100.0)),
            "effective_bandwidth_mbps": float(edge.bandwidth_mbps),
        },
        "task": {
            "task_type": observation.task.model_profile,
            "priority": int(observation.task.priority),
            "size_kb": observation.task.input_size_bytes / 1024.0,
            "deadline_ms": float(observation.task.deadline_ms),
            "cpu_demand_cycles_by_node": {
                action: observation.task.compute_cycles_for(action) / 1e9
                for action in ACTIONS
            },
            "model_profile_by_node": {
                action: observation.task.model_profile_for(action)
                for action in ACTIONS
            },
        },
        "step": int(round(observation.now_ms)),
    }


class FutureLlmMecStrategy:
    """Use futurellm-mec's prompt and decoder with this project's simulator."""

    name = "futurellm_mec"

    def __init__(
        self,
        config: dict[str, Any],
        fallback: Optional[StateCostStrategy] = None,
    ) -> None:
        self.config = config
        self.fallback = fallback or StateCostStrategy()
        repo = _repo_path(config, "futurellm_mec", "futurellm-mec")
        prompt_builder = _load_symbol(
            repo, "prompts/prompt_builder.py", "PromptBuilder", "edgecloud_future_prompt_builder"
        )
        decoder = _load_symbol(
            repo, "prompts/decision_decoder.py", "DecisionDecoder", "edgecloud_future_decision_decoder"
        )
        self.prompt_builder = prompt_builder(
            include_reasoning_steps=bool(config.get("reasoning_steps", False))
        )
        self.decoder = decoder(num_servers=2)
        self.min_decision_time_ms = float(config.get("min_decision_time_ms", 0.0))
        self.fallback_on_slow = bool(config.get("fallback_on_slow", True))
        self.fallback_deadline_buffer_ms = float(config.get("fallback_deadline_buffer_ms", 50.0))
        self.last_error: Optional[str] = None
        if config.get("backend", "mock") == "mock":
            self.client = FutureLlamaMockClient(config.get("simulated_latency_ms", 180.0))
        elif config.get("backend") in {"openai_compatible", "llama_api"}:
            key = os.environ.get(str(config.get("api_key_env", "EDGE_CLOUD_LLM_API_KEY")), "")
            self.client = OpenAICompatibleFutureLlamaClient(
                base_url=str(config.get("base_url", "")),
                model=str(config.get("model", "llama-3.1-8b-instruct")),
                api_key=key,
                timeout_s=float(config.get("timeout_s", 8.0)),
                max_tokens=int(config.get("max_tokens", 80)),
            )
        else:
            raise ValueError(f"Unsupported futurellm_mec backend: {config.get('backend')}")

    def choose(self, observation: Observation) -> Decision:
        started = time.perf_counter()
        raw = None
        try:
            prompt = self.prompt_builder.build(_futurellm_state(observation))
            raw, reported_ms = self.client.complete(prompt)
            result = self.decoder.decode(raw, fallback_action=1)
            action = {0: "local", 1: "edge", 2: "cloud"}[int(result.action)]
            elapsed_ms = (time.perf_counter() - started) * 1_000.0
            decision_time_ms = max(self.min_decision_time_ms, float(reported_ms), elapsed_ms)
            if (
                self.fallback_on_slow
                and decision_time_ms > max(0.0, observation.task.deadline_ms - self.fallback_deadline_buffer_ms)
            ):
                fallback = self.fallback.choose(observation)
                return Decision(
                    fallback.action,
                    max(decision_time_ms, fallback.decision_time_ms),
                    f"futurellm_mec_slow_fallback:{result.parse_method};llm_ms={decision_time_ms:.3f}",
                    raw_output=raw,
                )
            self.last_error = None
            return Decision(
                action,
                decision_time_ms,
                f"futurellm_mec:{result.parse_method}:{result.reason}",
                raw_output=raw,
            )
        except Exception as exc:
            self.last_error = str(exc)
            elapsed_ms = (time.perf_counter() - started) * 1_000.0
            fallback = self.fallback.choose(observation)
            return Decision(
                fallback.action,
                max(self.min_decision_time_ms, elapsed_ms, fallback.decision_time_ms),
                f"futurellm_mec_fallback:{type(exc).__name__}",
                raw_output=raw,
            )

    def reset(self) -> None:
        self.last_error = None


@dataclass
class _SmartTask:
    task_id: str
    size: float
    compute: float
    latency_req: float

    @property
    def compute_demand(self) -> float:
        return self.size * self.compute


class SmartEdgeOffloadStrategy:
    """Call smart-edgeoffload's predictor and DecisionEngine locally.

    The upstream checkout has no license file.  This adapter therefore loads
    its untouched files from a user-controlled local checkout and is excluded
    from the default formal suite.  It is intended for private research runs;
    do not redistribute the upstream source without obtaining permission.
    """

    name = "smart_edgeoffload"

    def __init__(self, config: dict[str, Any], fallback: Optional[StateCostStrategy] = None) -> None:
        self.config = config
        self.fallback = fallback or StateCostStrategy()
        repo = _repo_path(config, "smart_edgeoffload", "smart-edgeoffload")
        decision_engine = _load_symbol(
            repo, "edge/decision_engine.py", "DecisionEngine", "edgecloud_smart_decision_engine"
        )
        predictor = _load_symbol(
            repo, "edge/congestion_predictor.py", "CongestionPredictor", "edgecloud_smart_predictor"
        )
        self.engine = decision_engine(
            alpha=float(config.get("alpha", 0.75)),
            beta=float(config.get("beta", 0.0)),
            gamma=float(config.get("gamma", 0.25)),
            offload_margin=float(config.get("offload_margin", 0.08)),
            uncertainty_weight=float(config.get("uncertainty_weight", 0.35)),
        )
        self.predictor = predictor(verbose_init=False)
        self.edge_history: list[float] = []
        self.cloud_history: list[float] = []
        self.min_decision_time_ms = float(config.get("min_decision_time_ms", 0.0))

    @staticmethod
    def _external_task(observation: Observation) -> _SmartTask:
        size_mb = max(observation.task.input_size_bytes / 1_000_000.0, 1e-6)
        # The upstream predictor accepts one scalar demand.  Use the Edge
        # model as its primary forecast because the adapter is designed for
        # Edge-vs-Cloud selection; the simulator evaluates each final action
        # with the corresponding Local/Edge/Cloud model afterwards.
        total_mega_cycles = observation.task.compute_cycles_for("edge") / 1_000_000.0
        return _SmartTask(
            task_id=str(observation.task.task_id),
            size=size_mb,
            compute=total_mega_cycles / size_mb,
            latency_req=max(observation.task.deadline_ms / 1_000.0, 1e-6),
        )

    def choose(self, observation: Observation) -> Decision:
        started = time.perf_counter()
        try:
            edge = observation.nodes["edge"]
            cloud = observation.nodes["cloud"]
            local_ms = estimate_latency_ms(observation, "local")
            edge_wait_s = max(0.0, edge.estimated_wait_ms / 1_000.0)
            cloud_wait_s = max(0.0, cloud.estimated_wait_ms / 1_000.0)
            self.edge_history.append(edge_wait_s)
            self.cloud_history.append(cloud_wait_s)
            task = self._external_task(observation)
            edge_pred = self.predictor.predict_congestion(self.edge_history, silent=True)
            cloud_pred = self.predictor.predict_congestion(self.cloud_history, silent=True)
            edge_estimate = {
                "location": "edge",
                "delay": edge_wait_s + task.compute_demand / 240.0,
                "energy": 0.0,
                "wait_time": edge_wait_s,
                "uncertainty": 0.0,
                "risk": 0.0,
            }
            cloud_tx_s = ((task.size * 8.0) / max(cloud.bandwidth_mbps, 0.5))
            cloud_estimate = {
                "location": "cloud",
                "delay": cloud_wait_s + cloud_tx_s + max(0.0, cloud.rtt_ms / 1_000.0) + task.compute_demand / 900.0,
                "energy": 0.0,
                "wait_time": cloud_wait_s,
                "uncertainty": 0.02,
                "risk": 0.01,
            }
            external_action = self.engine.decide(
                task,
                edge_estimate,
                cloud_estimate,
                current_edge_backlog=edge_wait_s,
                current_cloud_backlog=cloud_wait_s,
                predicted_edge_backlog=edge_pred,
                predicted_cloud_backlog=cloud_pred,
            )
            # smart-edgeoffload exposes edge/cloud.  Preserve the three-node
            # contract by allowing local when its current estimate is better.
            candidate_ms = edge_estimate["delay"] * 1_000.0 if external_action == "edge" else cloud_estimate["delay"] * 1_000.0
            action = "local" if local_ms <= candidate_ms and local_ms <= observation.task.deadline_ms else external_action
            elapsed_ms = (time.perf_counter() - started) * 1_000.0
            return Decision(
                action,
                max(self.min_decision_time_ms, elapsed_ms),
                f"smart_edgeoffload:{external_action};local_ms={local_ms:.3f}",
            )
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - started) * 1_000.0
            fallback = self.fallback.choose(observation)
            return Decision(
                fallback.action,
                max(self.min_decision_time_ms, elapsed_ms, fallback.decision_time_ms),
                f"smart_edgeoffload_fallback:{type(exc).__name__}",
            )

    def reset(self) -> None:
        self.edge_history.clear()
        self.cloud_history.clear()
