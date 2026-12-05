"""Local Android-style face login demo.

This is an application boundary, not a replacement for the E1-E5 simulator.
It uses the real InsightFace embedding model and a real Qdrant vector store,
while the Local/Edge/Cloud execution and network conditions remain controlled
by the UI so the offloading decision can be demonstrated repeatably.
"""

from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Any
from uuid import uuid4, uuid5, NAMESPACE_URL

import cv2
import numpy as np

from .core import NodeObservation, Observation, Task
from .face_auth import MODEL_PACKS, load_face_benchmark
from .strategies import FixedStrategy, RuleStrategy, StateCostStrategy
from .workloads import FACE_NODE_HARDWARE, FACE_NODE_MODEL_NAMES, FACE_NODE_RUNTIME

try:
    from fastapi import FastAPI, WebSocket, WebSocketDisconnect
    from fastapi.responses import FileResponse
    from fastapi.staticfiles import StaticFiles
    from pydantic import BaseModel, Field
except ImportError as exc:  # pragma: no cover - dependency boundary
    raise RuntimeError("Install the app extra: python -m pip install -e .[app,face]") from exc


ROOT = Path(__file__).resolve().parents[2]
WEB_DIR = ROOT / "web"
BENCHMARK_PATH = ROOT / "configs" / "face_benchmark.json"
CHECKPOINT_DIR = ROOT / "experiments_v2" / "results" / "e1_e5_face_1n_real" / "checkpoints"

STRATEGIES = (
    "local",
    "edge",
    "cloud",
    "rule",
    "state",
    "dqn",
    "ddqn",
    "smart_edgeoffload",
)

ENDPOINT_PROFILES = {
    "local": "small",
    "edge": "medium",
    "cloud": "large",
}

POSES = ("up", "down", "left", "right", "front")
POSE_LABELS = {
    "up": "抬頭",
    "down": "低頭",
    "left": "向左",
    "right": "向右",
    "front": "正面",
}

SCENARIOS: dict[str, dict[str, Any]] = {
    "normal": {
        "label": "正常網路",
        "cpu_util": 35,
        "bandwidth_mbps": 80,
        "rtt_ms": 18,
        "queue_length": 1,
        "db_delay_ms": 0,
        "edge_available": True,
        "cloud_available": True,
    },
    "peak": {
        "label": "尖峰壅塞",
        "cpu_util": 82,
        "bandwidth_mbps": 15,
        "rtt_ms": 105,
        "queue_length": 7,
        "db_delay_ms": 8,
        "edge_available": True,
        "cloud_available": True,
    },
    "low_bandwidth": {
        "label": "低頻寬",
        "cpu_util": 45,
        "bandwidth_mbps": 4,
        "rtt_ms": 55,
        "queue_length": 2,
        "db_delay_ms": 0,
        "edge_available": True,
        "cloud_available": True,
    },
    "high_rtt": {
        "label": "高 RTT",
        "cpu_util": 42,
        "bandwidth_mbps": 70,
        "rtt_ms": 220,
        "queue_length": 2,
        "db_delay_ms": 0,
        "edge_available": True,
        "cloud_available": True,
    },
    "edge_down": {
        "label": "Edge 故障",
        "cpu_util": 55,
        "bandwidth_mbps": 60,
        "rtt_ms": 40,
        "queue_length": 3,
        "db_delay_ms": 0,
        "edge_available": False,
        "cloud_available": True,
    },
    "cloud_down": {
        "label": "Cloud 故障",
        "cpu_util": 45,
        "bandwidth_mbps": 60,
        "rtt_ms": 40,
        "queue_length": 2,
        "db_delay_ms": 0,
        "edge_available": True,
        "cloud_available": False,
    },
    "database_slow": {
        "label": "資料庫延遲",
        "cpu_util": 40,
        "bandwidth_mbps": 70,
        "rtt_ms": 25,
        "queue_length": 2,
        "db_delay_ms": 180,
        "edge_available": True,
        "cloud_available": True,
    },
}


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, float(value)))


def _decode_frame(data_url: str) -> np.ndarray:
    encoded = data_url.split(",", 1)[1] if "," in data_url else data_url
    raw = base64.b64decode(encoded)
    image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("無法讀取相機影像")
    return image


class QdrantTemplateStore:
    """Small Qdrant adapter with persistent local mode and server mode.

    Set EDGE_CLOUD_QDRANT_URL to use a local Qdrant service such as
    http://127.0.0.1:6333. Without it, qdrant-client's persistent local mode
    stores the same vector database under artifacts/qdrant_demo, which keeps
    the demo runnable when Docker is not installed.
    """

    collection = "face_templates_v1"

    def __init__(self) -> None:
        try:
            from qdrant_client import QdrantClient, models
        except ImportError as exc:  # pragma: no cover - dependency boundary
            raise RuntimeError("Install qdrant-client before starting the app") from exc
        self.models = models
        url = os.getenv("EDGE_CLOUD_QDRANT_URL", "").strip()
        local_path = os.getenv("EDGE_CLOUD_QDRANT_PATH", str(ROOT / "artifacts" / "qdrant_demo"))
        self.mode = "server" if url else "persistent_local"
        self.url = url or local_path
        self.client = QdrantClient(url=url) if url else QdrantClient(path=self.url)
        self._lock = threading.RLock()
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        with self._lock:
            try:
                exists = self.client.collection_exists(self.collection)
            except AttributeError:
                try:
                    self.client.get_collection(self.collection)
                    exists = True
                except Exception:
                    exists = False
            if not exists:
                self.client.create_collection(
                    collection_name=self.collection,
                    vectors_config=self.models.VectorParams(
                        size=512,
                        distance=self.models.Distance.COSINE,
                    ),
                )

    def _active_filter(self):
        return self.models.Filter(
            must=[
                self.models.FieldCondition(
                    key="active",
                    match=self.models.MatchValue(value=True),
                )
            ]
        )

    def register(
        self,
        user_id: str,
        embedding: np.ndarray,
        model_profile: str = "small",
        replica: str = "cloud",
        pose: str = "front",
        version: str | None = None,
    ) -> dict[str, Any]:
        version = version or uuid4().hex
        point_id = str(uuid5(NAMESPACE_URL, f"edgecloud:{replica}:{user_id}:{model_profile}:{pose}:{version}"))
        point = self.models.PointStruct(
            id=point_id,
            vector=embedding.astype(np.float32).tolist(),
            payload={
                "user_id": user_id,
                "active": True,
                "replica": replica,
                "model_profile": model_profile,
                "pose": pose,
                "template_version": version,
                "model_version": "insightface-arcface",
                "embedding_dim": 512,
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            },
        )
        with self._lock:
            self.client.upsert(collection_name=self.collection, points=[point], wait=True)
        return {"point_id": point_id, "user_id": user_id}

    def search(
        self,
        embedding: np.ndarray,
        limit: int = 5,
        model_profile: str = "small",
        replica: str = "cloud",
    ) -> list[dict[str, Any]]:
        query = embedding.astype(np.float32).tolist()
        query_filter = self.models.Filter(
            must=[
                self.models.FieldCondition(key="active", match=self.models.MatchValue(value=True)),
                self.models.FieldCondition(key="model_profile", match=self.models.MatchValue(value=model_profile)),
                self.models.FieldCondition(key="replica", match=self.models.MatchValue(value=replica)),
            ]
        )
        with self._lock:
            if hasattr(self.client, "query_points"):
                response = self.client.query_points(
                    collection_name=self.collection,
                    query=query,
                    query_filter=query_filter,
                    limit=limit,
                    with_payload=True,
                )
                points = response.points
            else:  # compatibility with older qdrant-client releases
                points = self.client.search(
                    collection_name=self.collection,
                    query_vector=query,
                    query_filter=query_filter,
                    limit=limit,
                    with_payload=True,
                )
        return [
            {
                "id": str(point.id),
                "score": float(point.score),
                "user_id": str((point.payload or {}).get("user_id", "unknown")),
            }
            for point in points
        ]

    def count(self, replica: str | None = None, model_profile: str | None = None) -> int:
        with self._lock:
            if replica is None and model_profile is None:
                return int(self.client.count(collection_name=self.collection, exact=True).count)
            conditions = [self.models.FieldCondition(key="active", match=self.models.MatchValue(value=True))]
            if replica:
                conditions.append(self.models.FieldCondition(key="replica", match=self.models.MatchValue(value=replica)))
            if model_profile:
                conditions.append(self.models.FieldCondition(key="model_profile", match=self.models.MatchValue(value=model_profile)))
            query_filter = self.models.Filter(must=conditions)
            return int(self.client.count(collection_name=self.collection, count_filter=query_filter, exact=True).count)

    def replica_counts(self) -> dict[str, int]:
        return {role: self.count(replica=role) for role in ("local", "edge", "cloud")}

    def delete_user(self, user_id: str) -> None:
        condition = self.models.Filter(
            must=[
                self.models.FieldCondition(
                    key="user_id",
                    match=self.models.MatchValue(value=user_id),
                )
            ]
        )
        with self._lock:
            self.client.delete(
                collection_name=self.collection,
                points_selector=self.models.FilterSelector(filter=condition),
                wait=True,
            )

    def health(self) -> dict[str, Any]:
        try:
            return {
                "ok": True,
                "mode": self.mode,
                "endpoint": self.url,
                "collection": self.collection,
                "templates": self.count(),
                "replicas": self.replica_counts(),
            }
        except Exception as exc:
            return {"ok": False, "mode": self.mode, "endpoint": self.url, "error": str(exc), "replicas": {}}


class FaceSyncOutbox:
    """Durable demo outbox for Cloud replication.

    It stores embeddings, never raw frames.  This is intentionally a small
    local-demo implementation; production deployment must encrypt this file
    with a device-managed key and enforce biometric retention rules.
    """

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path or ROOT / "artifacts" / "face_sync_outbox.json")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def _read(self) -> list[dict[str, Any]]:
        try:
            value = json.loads(self.path.read_text(encoding="utf-8"))
            return value if isinstance(value, list) else []
        except (OSError, json.JSONDecodeError):
            return []

    def _write(self, value: list[dict[str, Any]]) -> None:
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(self.path)

    @staticmethod
    def _encode(embedding: np.ndarray) -> str:
        return base64.b64encode(embedding.astype(np.float32).tobytes()).decode("ascii")

    @staticmethod
    def decode(value: str, dimension: int = 512) -> np.ndarray:
        raw = base64.b64decode(value)
        return np.frombuffer(raw, dtype=np.float32).reshape(dimension)

    def append(self, user_id: str, version: str, embeddings: dict[str, list[np.ndarray]]) -> None:
        entry = {
            "user_id": user_id,
            "version": version,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "embeddings": {
                profile: [self._encode(value) for value in values]
                for profile, values in embeddings.items()
            },
        }
        with self._lock:
            values = self._read()
            values.append(entry)
            self._write(values)

    def pending_count(self) -> int:
        with self._lock:
            return len(self._read())

    def sync_to_cloud(self, store: QdrantTemplateStore) -> int:
        synced = 0
        with self._lock:
            values = self._read()
            remaining: list[dict[str, Any]] = []
            for entry in values:
                try:
                    for profile, encoded_values in entry.get("embeddings", {}).items():
                        for pose_index, encoded in enumerate(encoded_values):
                            store.register(
                                str(entry["user_id"]),
                                self.decode(str(encoded)),
                                model_profile=str(profile),
                                replica="cloud",
                                pose=POSES[min(pose_index, len(POSES) - 1)],
                                version=str(entry["version"]),
                            )
                    synced += 1
                except Exception:
                    remaining.append(entry)
            self._write(remaining)
        return synced


class FaceEmbeddingService:
    def __init__(self, benchmark: dict[str, Any]) -> None:
        self.benchmark = benchmark
        self.apps: dict[str, Any] = {}
        self._lock = threading.RLock()

    def _app(self, profile: str):
        profile = profile if profile in MODEL_PACKS else "small"
        with self._lock:
            if profile not in self.apps:
                from insightface.app import FaceAnalysis

                app = FaceAnalysis(name=MODEL_PACKS[profile], providers=["CPUExecutionProvider"])
                # The offline LFW benchmark keeps its original crop geometry,
                # but the application receives native camera frames.  A larger
                # detector input is more tolerant of the five registration
                # poses and of a face that is not centered perfectly.
                app.prepare(ctx_id=-1, det_size=(640, 640))
                self.apps[profile] = app
            return self.apps[profile]

    def extract(self, image: np.ndarray, profile: str) -> tuple[np.ndarray, float, int]:
        started = time.perf_counter()
        with self._lock:
            faces = self._app(profile).get(image, max_num=1)
        if not faces:
            raise ValueError("沒有偵測到可用的人臉，請調整相機距離與光線")
        face = max(faces, key=lambda item: float((item.bbox[2] - item.bbox[0]) * (item.bbox[3] - item.bbox[1])))
        embedding = getattr(face, "normed_embedding", None)
        if embedding is None:
            embedding = np.asarray(face.embedding, dtype=np.float32)
            embedding /= max(1e-12, float(np.linalg.norm(embedding)))
        ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        payload_bytes = int(encoded.nbytes) if ok else int(image.nbytes)
        return np.asarray(embedding, dtype=np.float32), (time.perf_counter() - started) * 1_000.0, payload_bytes


@dataclass
class DemoRuntime:
    benchmark: dict[str, Any]
    store: QdrantTemplateStore
    embedder: FaceEmbeddingService
    outbox: FaceSyncOutbox
    settings: dict[str, Any] = field(default_factory=dict)
    telemetry: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.started_at = time.monotonic()
        self.settings = self.settings or self.settings_for("normal")
        self.telemetry = {"status": "ready", "message": "等待相機操作", **self.metrics()}
        self._strategy_cache: dict[str, Any] = {}

    def settings_for(self, scenario: str) -> dict[str, Any]:
        base = dict(SCENARIOS.get(scenario, SCENARIOS["normal"]))
        base.update({"scenario": scenario, "strategy": "ddqn", "profile": "auto", "registry_size": 100})
        return base

    def update_settings(self, incoming: dict[str, Any]) -> dict[str, Any]:
        scenario = str(incoming.get("scenario", self.settings.get("scenario", "normal")))
        base = self.settings_for(scenario)
        if scenario == self.settings.get("scenario"):
            base.update(self.settings)
        base.update(incoming)
        base["scenario"] = scenario
        base["strategy"] = str(base.get("strategy", "ddqn")) if str(base.get("strategy", "ddqn")) in STRATEGIES else "ddqn"
        base["profile"] = "auto"
        base["cpu_util"] = int(_clamp(base.get("cpu_util", 35), 0, 95))
        base["bandwidth_mbps"] = round(_clamp(base.get("bandwidth_mbps", 80), 0.1, 200), 1)
        base["rtt_ms"] = round(_clamp(base.get("rtt_ms", 18), 1, 500), 1)
        base["queue_length"] = int(_clamp(base.get("queue_length", 1), 0, 30))
        base["registry_size"] = int(_clamp(base.get("registry_size", 100), 1, 10_000))
        self.settings = base
        if bool(self.settings.get("cloud_available", True)) and self.outbox.pending_count():
            self.outbox.sync_to_cloud(self.store)
        self.telemetry.update(self.metrics())
        return self.settings

    def effective_conditions(self) -> dict[str, Any]:
        """Continuous scenario trace plus the user's manual offsets."""

        scenario = str(self.settings.get("scenario", "normal"))
        elapsed_ms = (time.monotonic() - self.started_at) * 1_000.0
        phase = elapsed_ms / 1_000.0
        seed = sum(ord(char) for char in scenario) % 17
        slow_wave = math.sin(phase * 0.72 + seed) * 0.5 + math.sin(phase * 1.91 + seed * 0.4) * 0.25
        burst = max(0.0, math.sin(phase * 0.33 + seed * 0.2)) ** 8
        cpu = _clamp(float(self.settings.get("cpu_util", 35)) + slow_wave * 6.0 + burst * (16.0 if scenario == "peak" else 8.0), 0.0, 95.0)
        bandwidth = max(0.1, float(self.settings.get("bandwidth_mbps", 80)) * (1.0 - max(0.0, slow_wave) * 0.18 - burst * (0.42 if scenario == "peak" else 0.15)))
        rtt = max(1.0, float(self.settings.get("rtt_ms", 18)) * (1.0 + max(0.0, slow_wave) * 0.28 + burst * (0.65 if scenario == "peak" else 0.25)))
        queue = max(0, int(round(float(self.settings.get("queue_length", 1)) + max(0.0, slow_wave) * 2.0 + burst * (5.0 if scenario == "peak" else 2.0))))
        db_delay = max(0.0, float(self.settings.get("db_delay_ms", 0)) + max(0.0, slow_wave) * 12.0 + burst * 25.0)
        return {"cpu_util": cpu, "bandwidth_mbps": bandwidth, "rtt_ms": rtt, "queue_length": queue, "db_delay_ms": db_delay}

    def node_observations(self) -> dict[str, NodeObservation]:
        s = self.settings
        conditions = self.effective_conditions()
        cpu = float(conditions["cpu_util"]) / 100.0
        queue = int(conditions["queue_length"])
        edge_available = bool(s.get("edge_available", True))
        cloud_available = bool(s.get("cloud_available", True))
        edge_bw = float(conditions["bandwidth_mbps"]) if edge_available else 0.0
        cloud_bw = max(0.0, float(conditions["bandwidth_mbps"]) * 0.45) if cloud_available else 0.0
        return {
            "local": NodeObservation("local", _clamp(cpu + 0.08, 0.0, 0.99), max(0, queue - 1), max(0, queue - 1) * 45, 0.0, 0.0, 2.0e9),
            "edge": NodeObservation("edge", _clamp(cpu + 0.03, 0.0, 0.99), queue, queue * 45, edge_bw, float(conditions["rtt_ms"]), 5.0e9),
            "cloud": NodeObservation("cloud", _clamp(cpu - 0.05, 0.0, 0.99), queue + 1, (queue + 1) * 70, cloud_bw, float(conditions["rtt_ms"]) + 100.0, 8.0e9),
        }

    def task(self, user_id: str | None = None, profile: str = "medium") -> Task:
        data = self.benchmark["profiles"][profile]
        deadline = {"small": 450.0, "medium": 850.0, "large": 1500.0}[profile]
        return Task(
            task_id=f"ui-{uuid4().hex[:12]}",
            arrival_ms=0.0,
            input_size_bytes=int(data["input_size_bytes"]),
            output_size_bytes=int(data["output_size_bytes"]),
            compute_cycles=float(data["compute_cycles"]),
            deadline_ms=deadline,
            model_profile=f"face_{profile}",
            user_id=user_id,
            embedding_dim=int(data["embedding_dim"]),
            template_store="cloud",
            metadata={"application": "face", "operation": "login", "registry_size": int(self.settings["registry_size"])},
        )

    def observation(self, user_id: str | None = None, profile: str = "medium") -> Observation:
        return Observation(now_ms=0.0, task=self.task(user_id, profile), nodes=self.node_observations(), source="android_demo")

    def strategy(self, name: str):
        if name in self._strategy_cache:
            return self._strategy_cache[name]
        if name in {"local", "edge", "cloud"}:
            value = FixedStrategy(name, name)
        elif name == "rule":
            value = RuleStrategy()
        elif name == "state":
            value = StateCostStrategy()
        elif name in {"dqn", "ddqn"}:
            try:
                from .rl import DQNAgent, FrozenRLStrategy

                checkpoint = CHECKPOINT_DIR / f"{name}.pt"
                value = FrozenRLStrategy(DQNAgent.load(checkpoint, device="cpu")) if checkpoint.exists() else StateCostStrategy()
            except Exception:
                value = StateCostStrategy()
        elif name == "smart_edgeoffload":
            try:
                from .opensource import SmartEdgeOffloadStrategy

                value = SmartEdgeOffloadStrategy({})
            except Exception:
                value = StateCostStrategy()
        else:
            value = StateCostStrategy()
        self._strategy_cache[name] = value
        return value

    def choose(self, user_id: str | None = None):
        observation = self.observation(user_id)
        return observation, self.strategy(self.settings["strategy"]).choose(observation)

    def metrics(self) -> dict[str, Any]:
        s = self.settings
        conditions = self.effective_conditions()
        health = self.store.health()
        return {
            "scenario": s.get("scenario", "normal"),
            "scenario_label": SCENARIOS.get(s.get("scenario", "normal"), {}).get("label", ""),
            "strategy": s.get("strategy", "ddqn"),
            "profile": s.get("profile", "small"),
            "cpu_util": float(conditions["cpu_util"]),
            "bandwidth_mbps": float(conditions["bandwidth_mbps"]),
            "rtt_ms": float(conditions["rtt_ms"]),
            "queue_length": int(conditions["queue_length"]),
            "db_delay_ms": float(conditions["db_delay_ms"]),
            "registry_size": int(s.get("registry_size", 0)),
            "qdrant": health,
            "pending_sync": self.outbox.pending_count(),
        }


class RegisterRequest(BaseModel):
    user_id: str = Field(min_length=1, max_length=80)
    images: list[str] = Field(default_factory=list, min_length=1, max_length=5)
    settings: dict[str, Any] = Field(default_factory=dict)


class SettingsRequest(BaseModel):
    settings: dict[str, Any] = Field(default_factory=dict)


def _phase_total(
    observation: Observation,
    action: str,
    embedding_ms: float,
    db_ms: float,
    settings: dict[str, Any],
    registry_replica: str = "cloud",
) -> dict[str, float]:
    node = observation.nodes[action]
    task = observation.task
    bandwidth = node.bandwidth_mbps
    transfer_ms = 0.0 if action == "local" else (node.rtt_ms + ((task.input_size_bytes + task.output_size_bytes) * 8 / max(0.1, bandwidth * 1_000_000.0) * 1_000.0))
    available = max(0.05, 1.0 - node.cpu_util)
    compute_ms = task.compute_cycles / max(1.0, node.capacity_cycles_per_s * available) * 1_000.0
    queue_ms = node.estimated_wait_ms
    db_extra = float(settings.get("db_delay_ms", 0))
    needs_cloud_lookup = registry_replica == "cloud" and action != "cloud"
    post_ms = db_ms + db_extra + (node.rtt_ms + (task.output_size_bytes * 8 / max(0.1, max(1.0, node.bandwidth_mbps) * 1_000_000.0) * 1_000.0) if needs_cloud_lookup else 0.0)
    return {
        "capture_ms": 8.0,
        "embedding_ms": float(embedding_ms),
        "decision_ms": 0.25,
        "transfer_ms": float(transfer_ms),
        "queue_ms": float(queue_ms),
        "compute_ms": float(compute_ms),
        "database_ms": float(db_ms + db_extra),
        "response_ms": 2.0,
        "post_inference_ms": float(post_ms),
        "total_ms": float(8.0 + embedding_ms + 0.25 + transfer_ms + queue_ms + compute_ms + post_ms + 2.0),
        "network_bytes": float(task.input_size_bytes + task.output_size_bytes + (task.embedding_dim or 512) * 4),
        "model_profile": task.model_profile,
        "registry_replica": registry_replica,
    }


async def _send_stage(websocket: WebSocket, stage: str, message: str, progress: int, metrics: dict[str, Any]) -> None:
    await websocket.send_json({"type": "stage", "stage": stage, "message": message, "progress": progress, "metrics": metrics})


async def _short_stage(seconds: float) -> None:
    await asyncio.sleep(max(0.03, min(0.35, seconds)))


benchmark = load_face_benchmark(BENCHMARK_PATH)
runtime = DemoRuntime(benchmark, QdrantTemplateStore(), FaceEmbeddingService(benchmark), FaceSyncOutbox())

app = FastAPI(title="EdgeCloud Face Login Demo", version="0.1.0")
app.mount("/static", StaticFiles(directory=str(WEB_DIR / "static")), name="static")


@app.get("/")
async def index():
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/config")
async def config():
    return {
        "strategies": list(STRATEGIES),
        "scenarios": [{"id": key, "label": value["label"]} for key, value in SCENARIOS.items()],
        "endpoint_profiles": [
            {
                "endpoint": endpoint,
                "profile": profile,
                "deployment_model": FACE_NODE_MODEL_NAMES[endpoint],
                "model_pack": MODEL_PACKS[profile],
                "hardware": FACE_NODE_HARDWARE[endpoint],
                "runtime": FACE_NODE_RUNTIME[endpoint],
            }
            for endpoint, profile in ENDPOINT_PROFILES.items()
        ],
        "settings": runtime.settings,
        "metrics": runtime.metrics(),
    }


@app.get("/api/health")
async def health():
    return {"app": "ok", "face_models": list(runtime.embedder.apps.keys()), "qdrant": runtime.store.health()}


@app.get("/api/telemetry")
async def telemetry():
    # The browser polls telemetry continuously.  Use that heartbeat to drain
    # the embedding outbox after a previously unavailable Cloud registry
    # becomes reachable again, without requiring another user action.
    if bool(runtime.settings.get("cloud_available", True)) and runtime.outbox.pending_count():
        synced = runtime.outbox.sync_to_cloud(runtime.store)
        if synced:
            runtime.telemetry.update(
                {
                    "message": f"Cloud 已恢復，完成 {synced} 筆暫存同步",
                    "sync_status": "synced",
                    "pending_sync": runtime.outbox.pending_count(),
                    "qdrant": runtime.store.health(),
                }
            )
    return runtime.telemetry


@app.post("/api/settings")
async def settings(request: SettingsRequest):
    return {"settings": runtime.update_settings(request.settings), "metrics": runtime.metrics()}


@app.post("/api/register")
async def register(request: RegisterRequest):
    started = time.perf_counter()
    runtime.update_settings(request.settings)
    if len(request.images) != len(POSES):
        return {"success": False, "reason": "pose_count_required", "message": "請完成上、下、左、右、正面五個姿勢"}
    user_id = request.user_id.strip()
    images = [_decode_frame(value) for value in request.images]
    embeddings: dict[str, list[np.ndarray]] = {profile: [] for profile in MODEL_PACKS}
    embedding_ms_by_profile: dict[str, float] = {profile: 0.0 for profile in MODEL_PACKS}
    payload_bytes = 0
    for pose_index, image in enumerate(images):
        for profile in MODEL_PACKS:
            try:
                embedding, elapsed_ms, payload = await asyncio.to_thread(runtime.embedder.extract, image, profile)
            except ValueError:
                pose_label = POSE_LABELS[POSES[pose_index]]
                return {
                    "success": False,
                    "reason": "pose_face_not_detected",
                    "pose": POSES[pose_index],
                    "message": f"{pose_label}姿勢沒有清楚偵測到臉，請重新擷取這五張註冊影像",
                }
            embeddings[profile].append(embedding)
            embedding_ms_by_profile[profile] += elapsed_ms
            payload_bytes = max(payload_bytes, payload)
    version = uuid4().hex
    replicas: dict[str, str] = {}
    cloud_available = bool(runtime.settings.get("cloud_available", True))
    edge_available = bool(runtime.settings.get("edge_available", True))
    roles_to_write = ["local"]
    if edge_available:
        roles_to_write.append("edge")
    if cloud_available:
        roles_to_write.append("cloud")
    try:
        for replica in roles_to_write:
            for profile, values in embeddings.items():
                for pose, embedding in zip(POSES, values):
                    await asyncio.to_thread(runtime.store.register, user_id, embedding, profile, replica, pose, version)
            replicas[replica] = "synced" if replica == "cloud" else "backup_ready"
    except Exception as exc:
        replicas["error"] = str(exc)
    if not cloud_available:
        runtime.outbox.append(user_id, version, embeddings)
        sync_status = "pending_sync"
        message = "已暫存 Local/Edge，等待 Cloud 同步"
    elif "cloud" in replicas:
        sync_status = "synced" if edge_available else "degraded"
        message = "註冊完成，所有可用端點已同步" if sync_status == "synced" else "註冊完成，但 Edge 備份未完成"
    else:
        sync_status = "failed"
        message = "Cloud 寫入失敗，註冊尚未確認"
    observation, decision = runtime.choose(user_id)
    cost = _phase_total(
        observation,
        decision.action,
        sum(embedding_ms_by_profile.values()),
        4.0 * len(POSES) * len(MODEL_PACKS),
        {**runtime.settings, **runtime.effective_conditions()},
        registry_replica="cloud" if cloud_available else "local",
    )
    cost["total_ms"] = (time.perf_counter() - started) * 1_000.0
    cost["embedding_ms_by_profile"] = embedding_ms_by_profile
    runtime.telemetry = {
        "status": "success" if sync_status in {"synced", "degraded", "pending_sync"} else "failed",
        "message": message,
        **runtime.metrics(),
        "operation": "register",
        "chosen_node": decision.action,
        "sync_status": sync_status,
        "replicas": replicas,
        "cost": cost,
    }
    return {
        "success": sync_status in {"synced", "degraded", "pending_sync"},
        "message": message,
        "user_id": user_id,
        "chosen_node": decision.action,
        "sync_status": sync_status,
        "replicas": replicas,
        "pending_sync": runtime.outbox.pending_count(),
        "cost": cost,
        "qdrant": runtime.store.health(),
        "payload_bytes": payload_bytes,
    }


@app.websocket("/ws/login")
async def login(websocket: WebSocket):
    await websocket.accept()
    try:
        payload = await websocket.receive_json()
        runtime.update_settings(payload.get("settings", {}))
        await _send_stage(websocket, "capture", "正在擷取相機畫面", 12, runtime.metrics())
        await _short_stage(0.08)
        image = _decode_frame(str(payload.get("image", "")))
        observation, decision = runtime.choose()
        action = decision.action
        if action == "cloud" and not runtime.settings.get("cloud_available", True):
            action = "edge" if runtime.settings.get("edge_available", True) else "local"
        if action == "edge" and not runtime.settings.get("edge_available", True):
            action = "cloud" if runtime.settings.get("cloud_available", True) else "local"
        profile = ENDPOINT_PROFILES[action]
        if action in {"local", "edge"} and runtime.store.count(replica=action, model_profile=profile) == 0:
            if runtime.settings.get("cloud_available", True) and runtime.store.count(replica="cloud", model_profile=profile):
                registry_replica = "cloud"
            else:
                await websocket.send_json({"type": "result", "success": False, "reason": "no_replica", "message": f"{action} 沒有可用的 {MODEL_PACKS[profile]} template replica", "metrics": runtime.metrics()})
                return
        else:
            registry_replica = action if action in {"local", "edge"} else "cloud"
        if registry_replica == "cloud" and not runtime.settings.get("cloud_available", True):
            await websocket.send_json({"type": "result", "success": False, "reason": "cloud_unavailable", "message": "Cloud 不可用，且目前沒有可用的離線 replica", "metrics": runtime.metrics()})
            return
        await _send_stage(websocket, "decision", f"{runtime.settings['strategy']} 選擇 {action} · {MODEL_PACKS[profile]}", 50, {**runtime.metrics(), "chosen_node": action, "endpoint_profile": profile, "registry_replica": registry_replica, "decision_reason": decision.reason, "decision_ms": decision.decision_time_ms})
        await _short_stage(decision.decision_time_ms / 1_000.0)
        await _send_stage(websocket, "embedding", f"正在執行 {MODEL_PACKS[profile]} embedding", 62, {**runtime.metrics(), "chosen_node": action, "endpoint_profile": profile})
        embedding, embedding_ms, payload_bytes = await asyncio.to_thread(runtime.embedder.extract, image, profile)
        await _short_stage(decision.decision_time_ms / 1_000.0)
        observation = Observation(now_ms=0.0, task=runtime.task(profile=profile), nodes=observation.nodes, source="android_demo")
        phase_settings = {**runtime.settings, **runtime.effective_conditions()}
        cost = _phase_total(observation, action, embedding_ms, 0.0, phase_settings, registry_replica=registry_replica)
        await _send_stage(websocket, "offload", f"正在模擬 {action} 傳輸、排隊與 {MODEL_PACKS[profile]} 推論", 75, {**runtime.metrics(), "chosen_node": action, "endpoint_profile": profile, "registry_replica": registry_replica, "cost": cost})
        await _short_stage((cost["transfer_ms"] + cost["queue_ms"] + cost["compute_ms"]) / 1_000.0)
        await _send_stage(websocket, "search", f"正在 {registry_replica} Qdrant 進行 {profile} 1:N template search", 88, {**runtime.metrics(), "chosen_node": action, "endpoint_profile": profile, "registry_replica": registry_replica, "cost": cost})
        db_started = time.perf_counter()
        matches = await asyncio.to_thread(runtime.store.search, embedding, 5, profile, registry_replica)
        db_ms = (time.perf_counter() - db_started) * 1_000.0
        cost = _phase_total(observation, action, embedding_ms, db_ms, phase_settings, registry_replica=registry_replica)
        await _short_stage((cost["database_ms"] + cost["post_inference_ms"]) / 1_000.0)
        threshold = float(benchmark["profiles"][profile]["threshold"])
        best = matches[0] if matches else None
        success = bool(best and float(best["score"]) >= threshold)
        total = cost["total_ms"]
        cost["total_ms"] = total
        final = {
            "success": success,
            "reason": "identified" if success else ("no_match" if best else "empty_registry"),
            "message": "登入成功" if success else ("登入失敗：相似度未達門檻" if best else "登入失敗：Cloud registry 沒有 template"),
            "identity": best["user_id"] if success and best else None,
            "similarity": float(best["score"]) if best else None,
            "threshold": threshold,
            "match_count": len(matches),
            "chosen_node": action,
            "endpoint_profile": profile,
            "registry_replica": registry_replica,
            "offline": registry_replica in {"local", "edge"} and not runtime.settings.get("cloud_available", True),
            "decision_reason": decision.reason,
            "payload_bytes": payload_bytes,
            "metrics": {**runtime.metrics(), "status": "success" if success else "failed", "message": "登入完成", "chosen_node": action, "endpoint_profile": profile, "registry_replica": registry_replica, "cost": cost},
            "cost": cost,
        }
        runtime.telemetry = final["metrics"]
        await websocket.send_json({"type": "result", **final})
    except WebSocketDisconnect:
        return
    except Exception as exc:
        runtime.telemetry = {"status": "error", "message": str(exc), **runtime.metrics()}
        await websocket.send_json({"type": "result", "success": False, "reason": "server_error", "message": str(exc), "metrics": runtime.telemetry})
        await websocket.close()


def main() -> None:
    import uvicorn

    host = os.getenv("EDGE_CLOUD_WEB_HOST", "127.0.0.1")
    port = int(os.getenv("EDGE_CLOUD_WEB_PORT", "8000"))
    # Passing the app object avoids importing this module a second time.  A
    # second import would open the persistent QdrantLocal folder twice and
    # correctly fail its single-process lock.
    uvicorn.run(app, host=host, port=port, reload=False)


if __name__ == "__main__":
    main()
