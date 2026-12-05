"""Configuration loading helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .core import NodeConfig
from .strategies import RuleConfig


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def node_configs(config: dict[str, Any]) -> list[NodeConfig]:
    result = []
    for name in ("local", "edge", "cloud"):
        value = config.get("nodes", {}).get(name, {})
        result.append(
            NodeConfig(
                name=name,
                capacity_cycles_per_s=float(value.get("capacity_cycles_per_s", 1.0e9)),
                max_parallel=int(value.get("max_parallel", 1)),
                base_background_load=float(value.get("base_background_load", 0.1)),
                bandwidth_mbps=float(value.get("bandwidth_mbps", 0.0)),
                rtt_ms=float(value.get("rtt_ms", 0.0)),
                distance_km=float(value.get("distance_km", 0.0)),
                packet_loss_rate=float(value.get("packet_loss_rate", 0.0)),
            )
        )
    return result


def rule_config(config: dict[str, Any]) -> RuleConfig:
    value = config.get("rule", {})
    return RuleConfig(
        local_cpu_max=float(value.get("local_cpu_max", 0.70)),
        edge_cpu_max=float(value.get("edge_cpu_max", 0.80)),
        cloud_cpu_max=float(value.get("cloud_cpu_max", 0.90)),
        edge_queue_max=int(value.get("edge_queue_max", 4)),
        cloud_queue_max=int(value.get("cloud_queue_max", 12)),
        edge_bandwidth_min_mbps=float(value.get("edge_bandwidth_min_mbps", 10.0)),
        cloud_bandwidth_min_mbps=float(value.get("cloud_bandwidth_min_mbps", 5.0)),
        edge_rtt_max_ms=float(value.get("edge_rtt_max_ms", 100.0)),
        cloud_rtt_max_ms=float(value.get("cloud_rtt_max_ms", 250.0)),
        fallback_order=tuple(value.get("fallback_order", ["edge", "local", "cloud"])),
    )

