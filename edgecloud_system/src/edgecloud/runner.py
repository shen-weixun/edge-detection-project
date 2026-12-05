"""Experiment execution and result serialization."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

from .config import load_config, node_configs, rule_config
from .core import Decision, NetworkCondition, ObservationPerturbation, OffloadingSimulator, TaskOutcome
from .rl import DQNAgent, DQNConfig, FrozenRLStrategy, train_agent
from .opensource import FutureLlmMecStrategy, OPEN_SOURCE_REFERENCES, SmartEdgeOffloadStrategy
from .strategies import (
    FixedStrategy,
    GreedyOracleStrategy,
    RuleStrategy,
    StateCostStrategy,
    build_api_strategy,
    OfflineOracleStrategy,
)
from .workloads import (
    DEFAULT_NODES,
    NetworkTraceProfile,
    Scenario,
    StaticProfile,
    TraceProfile,
    all_scenarios,
    e2_scenarios,
    e3_scenarios,
    workload_for_rate,
)


def build_strategies(
    config: dict[str, Any],
    dqn_checkpoint: Optional[str | Path] = None,
    ddqn_checkpoint: Optional[str | Path] = None,
    include_oracles: bool = True,
    include_offline_oracle: bool = False,
    include_opensource: bool = False,
    include_api: bool = True,
    include_futurellm: bool = True,
) -> dict[str, Any]:
    decision_times = config.get("simulation", {}).get("decision_time_ms", {})
    strategies: dict[str, Any] = {
        "local": FixedStrategy("local", "local", float(decision_times.get("local", 0.01))),
        "edge": FixedStrategy("edge", "edge", float(decision_times.get("edge", 0.01))),
        "cloud": FixedStrategy("cloud", "cloud", float(decision_times.get("cloud", 0.01))),
        "rule": RuleStrategy(rule_config(config), float(decision_times.get("rule", 0.05))),
        "state": StateCostStrategy(float(decision_times.get("state", 0.10))),
    }
    if include_api:
        strategies["api"] = build_api_strategy(config)
    if dqn_checkpoint:
        strategies["dqn"] = FrozenRLStrategy(DQNAgent.load(dqn_checkpoint))
    if ddqn_checkpoint:
        strategies["ddqn"] = FrozenRLStrategy(DQNAgent.load(ddqn_checkpoint))
    if include_opensource:
        references = config.get("opensource", {})
        future_config = references.get("futurellm_mec", {})
        smart_config = references.get("smart_edgeoffload", {})
        if include_futurellm and future_config.get("enabled", True):
            # When a frozen DDQN checkpoint is available, futurellm_mec becomes
            # a real hybrid: LLM proposes, DDQN provides the safe fallback.
            # Without a checkpoint the adapter falls back to StateCostStrategy.
            future_fallback = strategies.get("ddqn", StateCostStrategy())
            strategies["futurellm_mec"] = FutureLlmMecStrategy(
                future_config,
                fallback=future_fallback,
            )
        if smart_config.get("enabled", True):
            strategies["smart_edgeoffload"] = SmartEdgeOffloadStrategy(smart_config)
    if include_oracles:
        strategies["greedy_oracle"] = GreedyOracleStrategy()
    if include_offline_oracle:
        strategies["offline_oracle"] = OfflineOracleStrategy()
    return strategies


def _metric_row(
    scenario: Scenario,
    strategy_name: str,
    task: Any,
    outcome: TaskOutcome,
    seed: int,
    oracle_latency_ms: float | None = None,
) -> dict[str, Any]:
    regret = None
    if oracle_latency_ms is not None and outcome.end_to_end_ms != float("inf"):
        regret = outcome.end_to_end_ms - oracle_latency_ms
    metadata = dict(task.metadata)
    application = str(metadata.get("application", ""))
    is_face = application == "face"
    auth_accepted = 1
    if is_face and metadata.get("operation") == "login":
        # Authentication quality belongs to the model that actually ran, not
        # to the task's requested profile.  This keeps fixed Local/Edge/Cloud
        # baselines and learned policies comparable when they choose
        # different model packs.
        genuine = int(metadata.get("is_genuine", 1))
        draw = float(metadata.get("authentication_draw", 0.0))
        endpoint_quality = task.model_quality_for(outcome.chosen_node)
        endpoint_auth = metadata.get("endpoint_authentication", {})
        profile_metrics = endpoint_auth.get(outcome.chosen_node, {}) if isinstance(endpoint_auth, Mapping) else {}
        probability = float(
            profile_metrics.get("tar", endpoint_quality) if genuine else profile_metrics.get("fmr", 0.01)
        )
        auth_accepted = int(draw < probability)
    elif is_face:
        auth_accepted = int(metadata.get("authentication_accepted", 1))
    authentication_success = int(outcome.success and (auth_accepted if metadata.get("operation") == "login" else 1))
    if not outcome.success:
        authentication_result = "system_failure"
    elif metadata.get("operation") == "register":
        authentication_result = "registered"
    elif auth_accepted:
        authentication_result = "accepted"
    else:
        authentication_result = "rejected"
    return {
        "experiment": scenario.experiment,
        "scenario": scenario.name,
        "strategy": strategy_name,
        "task_id": outcome.task_id,
        "seed": seed,
        "chosen_node": outcome.chosen_node,
        "arrival_ms": outcome.arrival_ms,
        "decision_time_ms": outcome.decision_time_ms,
        "transfer_ms": outcome.transfer_ms,
        "queue_wait_ms": outcome.queue_wait_ms,
        "compute_ms": outcome.compute_ms,
        "end_to_end_ms": outcome.end_to_end_ms,
        "deadline_ms": outcome.deadline_at_ms - outcome.arrival_ms,
        "deadline_met": int(outcome.deadline_met),
        "success": int(outcome.success),
        "reward": outcome.reward,
        "failure_reason": outcome.failure_reason,
        "decision_reason": outcome.decision_reason,
        "capture_preprocess_ms": float(metadata.get("capture_preprocess_ms", 0.0)),
        "post_inference_ms": outcome.post_inference_ms,
        "database_ms": float(metadata.get("database_ms", 0.0)),
        "response_ms": float(metadata.get("response_ms", 0.0)),
        "application": application,
        "operation": str(metadata.get("operation", "")),
        "face_profile": outcome.model_profile or task.model_profile_for(outcome.chosen_node),
        "requested_face_profile": str(metadata.get("requested_face_profile", metadata.get("face_profile", ""))),
        "embedding_model": str(metadata.get("endpoint_model_packs", {}).get(outcome.chosen_node, metadata.get("embedding_model", ""))),
        "deployment_model": str(metadata.get("endpoint_model_names", {}).get(outcome.chosen_node, "")),
        "endpoint_hardware": str(metadata.get("endpoint_hardware", {}).get(outcome.chosen_node, "")),
        "inference_runtime": str(metadata.get("endpoint_runtime", {}).get(outcome.chosen_node, "")),
        "model_precision": str(metadata.get("endpoint_precision", {}).get(outcome.chosen_node, "")),
        "model_weight_mb": float(metadata.get("endpoint_weight_mb", {}).get(outcome.chosen_node, float("nan"))),
        "model_compute_cycles": outcome.model_compute_cycles or task.compute_cycles_for(outcome.chosen_node),
        "model_quality": outcome.model_quality,
        "registry_size": int(metadata.get("registry_size", 0)),
        "similarity_score": float(metadata.get("similarity_score", "nan")),
        "similarity_threshold": float(metadata.get("similarity_threshold", "nan")),
        "is_genuine": int(metadata.get("is_genuine", 0)),
        "authentication_accepted": auth_accepted,
        "authentication_success": authentication_success,
        "authentication_result": authentication_result,
        "offline_registry_available": int(bool(metadata.get("offline_registry_available", False))),
        "registry_sync_pending": int(
            bool(metadata.get("offline_registry_available", False))
            and metadata.get("operation") == "register"
            and outcome.chosen_node != "cloud"
            and outcome.success
        ),
        "quality_source": str(metadata.get("quality_source", "")),
        "result_consistent": int(not is_face or outcome.success),
        "oracle_latency_ms": oracle_latency_ms,
        "regret_ms": regret,
        "metadata": json.dumps(dict(scenario.metadata), sort_keys=True),
    }


def run_scenario(
    scenario: Scenario,
    strategy_name: str,
    strategy: Any,
    config: dict[str, Any],
    seed: int,
) -> list[dict[str, Any]]:
    simulation = config.get("simulation", {})
    simulator = OffloadingSimulator(
        node_configs(config),
        profile=scenario.profile,
        deadline_penalty=float(simulation.get("deadline_penalty", 5.0)),
        failure_penalty=float(simulation.get("failure_penalty", 20.0)),
        perturbation=scenario.perturbation,
        seed=seed,
    )
    outcomes = simulator.run(scenario.tasks, strategy, scenario.perturbation)
    # Oracle is calculated on an independent clean simulator so noisy or stale
    # observations cannot contaminate the reference value.
    oracle_simulator = OffloadingSimulator(
        node_configs(config),
        profile=scenario.profile,
        deadline_penalty=float(simulation.get("deadline_penalty", 5.0)),
        failure_penalty=float(simulation.get("failure_penalty", 20.0)),
        perturbation=ObservationPerturbation(),
        seed=seed,
    )
    oracle_latencies: list[float] = []
    for task in sorted(scenario.tasks, key=lambda item: (item.arrival_ms, item.task_id)):
        predictions = {
            action: oracle_simulator.preview(task, action, 0.0)
            for action in ("local", "edge", "cloud")
        }
        oracle_action = min(predictions, key=lambda action: predictions[action].end_to_end_ms)
        oracle_outcome = oracle_simulator.apply(task, Decision(oracle_action, 0.0, "oracle"))
        oracle_latencies.append(oracle_outcome.end_to_end_ms)
    ordered_tasks = sorted(scenario.tasks, key=lambda item: (item.arrival_ms, item.task_id))
    return [
        _metric_row(scenario, strategy_name, task, outcome, seed, oracle_latency)
        for task, outcome, oracle_latency in zip(ordered_tasks, outcomes, oracle_latencies)
    ]


def run_suite(
    config: dict[str, Any],
    output_dir: str | Path,
    scenarios: Optional[Iterable[Scenario]] = None,
    strategy_names: Optional[Iterable[str]] = None,
    dqn_checkpoint: Optional[str | Path] = None,
    ddqn_checkpoint: Optional[str | Path] = None,
    include_oracles: bool = True,
    include_offline_oracle: bool = False,
    include_opensource: bool = False,
) -> Path:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    seed = int(config.get("simulation", {}).get("seed", 20261128))
    scenario_list = list(scenarios or all_scenarios(seed))
    strategies = build_strategies(
        config,
        dqn_checkpoint,
        ddqn_checkpoint,
        include_oracles,
        include_offline_oracle,
        include_opensource,
    )
    selected = list(strategy_names or strategies.keys())
    missing = [name for name in selected if name not in strategies]
    if missing:
        raise ValueError(f"Strategies unavailable: {missing}. Train/load DQN and DDQN checkpoints first.")
    rows: list[dict[str, Any]] = []
    for scenario in scenario_list:
        for name in selected:
            rows.extend(run_scenario(scenario, name, strategies[name], config, seed))
    result_file = output_path / "task_results.csv"
    fieldnames = list(rows[0].keys()) if rows else []
    with result_file.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    with (output_path / "run_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "seed": seed,
                "scenario_count": len(scenario_list),
                "strategies": selected,
                "dqn_checkpoint": str(dqn_checkpoint) if dqn_checkpoint else None,
                "ddqn_checkpoint": str(ddqn_checkpoint) if ddqn_checkpoint else None,
                "include_opensource": include_opensource,
                "opensource_references": OPEN_SOURCE_REFERENCES if include_opensource else {},
            },
            handle,
            indent=2,
        )
    return result_file


def train_checkpoints(
    config: dict[str, Any],
    output_dir: str | Path,
    algorithms: Iterable[str] = ("dqn", "ddqn"),
) -> dict[str, Path]:
    """Train selected DQN-family checkpoints on a common train-only workload."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    training = config.get("training", {})
    dqn_config = DQNConfig(
        episodes=int(training.get("episodes", 160)),
        tasks_per_episode=int(training.get("tasks_per_episode", 48)),
        replay_capacity=int(training.get("replay_capacity", 20_000)),
        batch_size=int(training.get("batch_size", 64)),
        warmup_steps=int(training.get("warmup_steps", 500)),
        gamma=float(training.get("gamma", 0.98)),
        learning_rate=float(training.get("learning_rate", 5e-4)),
        target_update_interval=int(training.get("target_update_interval", 250)),
        train_interval=int(training.get("train_interval", 1)),
        epsilon_start=float(training.get("epsilon_start", 1.0)),
        epsilon_end=float(training.get("epsilon_end", 0.05)),
        epsilon_decay_steps=int(training.get("epsilon_decay_steps", 7_000)),
        hidden_sizes=tuple(int(value) for value in training.get("hidden_sizes", [128, 128])),
        seed=int(training.get("seed", 20261128)),
    )
    # Determine the observation dimension without training.
    probe_tasks = workload_for_rate(8.0, 2, "uniform", dqn_config.seed)
    probe_sim = OffloadingSimulator(node_configs(config), profile=StaticProfile(), seed=dqn_config.seed)
    observation_dim = int(probe_sim.observe(probe_tasks[0]).vector().shape[0])

    def simulator_factory(episode: int) -> OffloadingSimulator:
        # Training deliberately covers the operating regions that make the
        # decision problem non-trivial: balanced, edge-congested,
        # cloud-congested, and time-varying conditions.  The evaluation suite
        # remains held out by seed/scenario so the checkpoint is not tuned to a
        # single hand-picked trace.
        mode = episode % 6
        if mode == 0:
            profile = StaticProfile(
                {"local": 0.20, "edge": 0.20, "cloud": 0.20},
                {"edge": NetworkCondition(30.0, 5.0, 1.0), "cloud": NetworkCondition(20.0, 30.0, 100.0)},
            )
            perturbation = ObservationPerturbation()
        elif mode == 1:
            profile = StaticProfile(
                {"local": 0.20, "edge": 0.78, "cloud": 0.20},
                {"edge": NetworkCondition(8.0, 80.0, 1.0), "cloud": NetworkCondition(20.0, 30.0, 100.0)},
            )
            perturbation = ObservationPerturbation(state_age_ms=100.0)
        elif mode == 2:
            profile = StaticProfile(
                {"local": 0.20, "edge": 0.20, "cloud": 0.76},
                {"edge": NetworkCondition(30.0, 5.0, 1.0), "cloud": NetworkCondition(4.0, 120.0, 100.0)},
            )
            perturbation = ObservationPerturbation(relative_error=0.05)
        elif mode == 3:
            profile = StaticProfile(
                {"local": 0.55, "edge": 0.42, "cloud": 0.30},
                {"edge": NetworkCondition(25.0, 35.0, 1.0), "cloud": NetworkCondition(10.0, 90.0, 100.0)},
            )
            perturbation = ObservationPerturbation(relative_error=0.10)
        else:
            profile = NetworkTraceProfile(
                duration_ms=8_000.0,
                seed=dqn_config.seed + episode,
                mode=("s02_sudden_congestion" if mode == 4 else "s03_periodic_bandwidth"),
                base_nodes=node_configs(config),
            )
            perturbation = ObservationPerturbation(
                state_age_ms=100.0 if mode == 4 else 250.0,
                relative_error=0.05 if mode == 4 else 0.10,
            )
        return OffloadingSimulator(
            node_configs(config),
            profile=profile,
            deadline_penalty=float(config.get("simulation", {}).get("deadline_penalty", 5.0)),
            failure_penalty=float(config.get("simulation", {}).get("failure_penalty", 20.0)),
            perturbation=perturbation,
            seed=dqn_config.seed + episode,
        )

    def workload_factory(episode: int, count: int):
        rates = (6.0, 10.0, 18.0, 24.0)
        orders = ("random", "uniform", "complex_concentrated", "urgent_concentrated")
        rate = rates[episode % len(rates)]
        order = orders[episode % len(orders)]
        return workload_for_rate(rate, count, order, dqn_config.seed + episode)

    checkpoints: dict[str, Path] = {}
    histories: dict[str, list[float]] = {}
    selected_algorithms = tuple(algorithms)
    invalid = set(selected_algorithms) - {"dqn", "ddqn"}
    if invalid:
        raise ValueError(f"Unsupported checkpoint algorithms: {sorted(invalid)}")
    for algorithm in selected_algorithms:
        checkpoint = output_path / f"{algorithm}.pt"
        _, rewards = train_agent(
            algorithm,
            simulator_factory,
            workload_factory,
            observation_dim,
            dqn_config,
            checkpoint,
        )
        checkpoints[algorithm] = checkpoint
        histories[algorithm] = rewards
    with (output_path / "training_history.json").open("w", encoding="utf-8") as handle:
        json.dump(histories, handle)
    with (output_path / "training_history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("episode", "dqn_mean_reward", "ddqn_mean_reward"))
        max_length = max((len(values) for values in histories.values()), default=0)
        for index in range(max_length):
            writer.writerow(
                (
                    index + 1,
                    histories.get("dqn", [""] * max_length)[index] if index < len(histories.get("dqn", [])) else "",
                    histories.get("ddqn", [""] * max_length)[index] if index < len(histories.get("ddqn", [])) else "",
                )
            )
    return checkpoints

