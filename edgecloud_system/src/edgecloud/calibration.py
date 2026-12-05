"""Convert benchmark/trace CSVs into auditable simulator calibration JSON.

The module deliberately does not download a dataset or guess a hardware
mapping. It accepts cleaned CSVs so the report can preserve source URL,
download date, filters and units next to the generated calibration output.
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np


QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)


def _summary(values: Iterable[float]) -> dict[str, float]:
    array = np.asarray(list(values), dtype=float)
    array = array[np.isfinite(array)]
    if not len(array):
        return {}
    return {
        f"p{int(q * 100):02d}": float(np.quantile(array, q))
        for q in QUANTILES
    }


def _read(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def calibrate_network(path: str | Path) -> dict[str, Any]:
    rows = _read(path)
    by_node: dict[str, dict[str, list[float]]] = {}
    for row in rows:
        node = row.get("node", "all") or "all"
        bucket = by_node.setdefault(node, {"bandwidth_mbps": [], "rtt_ms": [], "packet_loss": []})
        for field in bucket:
            if row.get(field, "") not in {"", None}:
                bucket[field].append(float(row[field]))
    return {
        node: {field: _summary(values) for field, values in fields.items() if values}
        for node, fields in by_node.items()
    }


def calibrate_cpu(path: str | Path) -> dict[str, Any]:
    rows = _read(path)
    by_node: dict[str, list[float]] = {}
    for row in rows:
        node = row.get("node", "all") or "all"
        key = "cpu_util_percent" if row.get("cpu_util_percent", "") not in {"", None} else "cpu_util"
        if row.get(key, "") not in {"", None}:
            value = float(row[key])
            if key == "cpu_util_percent":
                value /= 100.0
            by_node.setdefault(node, []).append(value)
    return {node: _summary(values) for node, values in by_node.items()}


def calibrate_benchmark(path: str | Path) -> dict[str, Any]:
    rows = _read(path)
    result: dict[str, Any] = {}
    for row in rows:
        node = row.get("node", "unknown")
        profile = row.get("model_profile", "unknown")
        cycles = float(row["compute_cycles"])
        inference_ms = float(row["inference_ms"])
        capacity = cycles / max(1e-9, inference_ms / 1_000.0)
        key = f"{node}:{profile}"
        bucket = result.setdefault(key, {"effective_capacity_cycles_per_s": [], "inference_ms": [], "concurrency": []})
        bucket["effective_capacity_cycles_per_s"].append(capacity)
        bucket["inference_ms"].append(inference_ms)
        if row.get("concurrency", "") not in {"", None}:
            bucket["concurrency"].append(float(row["concurrency"]))
    return {
        key: {
            field: _summary(values)
            for field, values in fields.items()
            if values
        }
        for key, fields in result.items()
    }


def calibrate(
    output: str | Path,
    network_csv: Optional[str | Path] = None,
    cpu_csv: Optional[str | Path] = None,
    benchmark_csv: Optional[str | Path] = None,
    source_notes: Optional[dict[str, str]] = None,
) -> Path:
    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_notes": source_notes or {},
        "inputs": {},
        "calibration": {},
    }
    if network_csv:
        payload["inputs"]["network_csv"] = str(network_csv)
        payload["calibration"]["network"] = calibrate_network(network_csv)
    if cpu_csv:
        payload["inputs"]["cpu_csv"] = str(cpu_csv)
        payload["calibration"]["cpu"] = calibrate_cpu(cpu_csv)
    if benchmark_csv:
        payload["inputs"]["benchmark_csv"] = str(benchmark_csv)
        payload["calibration"]["benchmark"] = calibrate_benchmark(benchmark_csv)
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return target

