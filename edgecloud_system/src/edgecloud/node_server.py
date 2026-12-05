"""Universal Local/Edge/Cloud node server for the Android face-login client.

The same FastAPI application is used by Edge and Cloud.  A JSON profile chooses
the role, model pack, queue capacity and baseline network conditions.  The
server intentionally exposes measured timing fields so the Android client can
render the decision/transfer/compute/return breakdown without inventing it.
"""

from __future__ import annotations

import asyncio
import base64
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import random
import socket
import time
from typing import Any
from uuid import uuid4

import cv2
import numpy as np
try:
    import psutil
except ImportError:  # pragma: no cover - the Docker image installs psutil
    psutil = None
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from .face_auth import MODEL_PACKS


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROFILE = ROOT / "node_server" / "profiles" / "edge.json"
# Keep duplicate registration at or below the login acceptance threshold.
# Otherwise a face could log in as an existing user but register again under
# a second ID when its registration score falls between the two thresholds.
DUPLICATE_FACE_THRESHOLD = 0.35


@dataclass
class NodeProfile:
    node_id: str
    role: str
    model_profile: str
    model_pack: str
    capacity_gcycles_per_s: float
    initial_cpu_percent: float
    initial_memory_percent: float
    max_concurrent_tasks: int
    max_queue_size: int
    bandwidth_mbps: float
    rtt_ms: float
    packet_loss_percent: float

    @classmethod
    def load(cls, path: str | Path) -> "NodeProfile":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        resources = payload.get("resources", {})
        initial = payload.get("initial_state", {})
        network = payload.get("network", {})
        return cls(
            node_id=str(payload.get("node_id", "node-01")),
            role=str(payload.get("role", "edge")),
            model_profile=str(payload.get("model_profile", "medium")),
            model_pack=str(payload.get("model_pack", MODEL_PACKS.get("medium", "buffalo_s"))),
            capacity_gcycles_per_s=float(resources.get("target_gcycles_per_second", 2.4)),
            initial_cpu_percent=float(initial.get("cpu_load_percent", 20.0)),
            initial_memory_percent=float(initial.get("memory_load_percent", 30.0)),
            max_concurrent_tasks=max(1, int(resources.get("max_concurrent_tasks", 2))),
            max_queue_size=max(1, int(resources.get("max_queue_size", 32))),
            bandwidth_mbps=max(0.0, float(network.get("upload_mbps", 30.0))),
            rtt_ms=max(0.0, float(network.get("target_rtt_ms", 5.0))),
            packet_loss_percent=max(0.0, min(99.0, float(network.get("packet_loss_percent", 0.0)))),
        )


@dataclass
class ResourceState:
    cpu_mode: str = "auto"
    cpu_percent: float = 20.0
    bandwidth_mode: str = "auto"
    bandwidth_mbps: float = 30.0
    rtt_mode: str = "auto"
    rtt_ms: float = 5.0
    packet_loss_mode: str = "auto"
    packet_loss_percent: float = 0.0
    scenario: str = "normal"
    cloud_available: bool = True
    edge_available: bool = True
    updated_at: float = field(default_factory=time.monotonic)


class ResourceRequest(BaseModel):
    cpu_mode: str = Field(default="auto", pattern="^(auto|manual)$")
    cpu_percent: float = Field(default=20.0, ge=0.0, le=99.0)
    bandwidth_mode: str = Field(default="auto", pattern="^(auto|manual)$")
    bandwidth_mbps: float = Field(default=30.0, ge=0.0, le=10_000.0)
    rtt_mode: str = Field(default="auto", pattern="^(auto|manual)$")
    rtt_ms: float = Field(default=5.0, ge=0.0, le=60_000.0)
    packet_loss_mode: str = Field(default="auto", pattern="^(auto|manual)$")
    packet_loss_percent: float = Field(default=0.0, ge=0.0, le=99.0)
    scenario: str = Field(default="normal", max_length=80)
    cloud_available: bool = True
    edge_available: bool = True


class ScenarioRequest(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    resources: ResourceRequest | None = None


class ImageRequest(BaseModel):
    image_base64: str = Field(min_length=20)
    user_id: str | None = Field(default=None, max_length=80)
    threshold: float = Field(default=0.35, ge=-1.0, le=1.0)


class RegisterRequest(BaseModel):
    user_id: str = Field(min_length=1, max_length=80)
    images_base64: list[str] = Field(min_length=1, max_length=5)


class EmbeddingRequest(BaseModel):
    user_id: str = Field(min_length=1, max_length=80)
    embedding_base64: str = Field(min_length=20)
    pose: str = Field(default="front", max_length=20)


def _decode_image(value: str) -> np.ndarray:
    encoded = value.split(",", 1)[-1]
    try:
        raw = base64.b64decode(encoded, validate=True)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="INVALID_IMAGE") from exc
    image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="INVALID_IMAGE")
    return image


def _decode_embedding(value: str, dimension: int = 512) -> np.ndarray:
    try:
        raw = base64.b64decode(value, validate=True)
        embedding = np.frombuffer(raw, dtype=np.float32)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="INVALID_EMBEDDING") from exc
    if embedding.size != dimension:
        raise HTTPException(status_code=400, detail="INVALID_EMBEDDING_DIMENSION")
    norm = float(np.linalg.norm(embedding))
    return embedding / max(norm, 1e-12)


class EmbeddingEngine:
    def __init__(self, model_profile: str) -> None:
        self.model_profile = model_profile
        self.model_pack = MODEL_PACKS.get(model_profile, model_profile)
        self._app: Any = None
        self._lock = asyncio.Lock()

    async def _load(self) -> Any:
        if self._app is not None:
            return self._app
        async with self._lock:
            if self._app is not None:
                return self._app
            try:
                from insightface.app import FaceAnalysis
            except ImportError as exc:  # pragma: no cover - optional runtime
                raise RuntimeError("MODEL_UNAVAILABLE") from exc
            app = FaceAnalysis(name=self.model_pack, providers=["CPUExecutionProvider"])
            app.prepare(ctx_id=-1, det_size=(640, 640))
            self._app = app
        return self._app

    async def extract(self, image: np.ndarray) -> tuple[np.ndarray, float, int]:
        started = time.perf_counter()
        app = await self._load()
        faces = await asyncio.to_thread(app.get, image, max_num=1)
        if not faces:
            raise RuntimeError("NO_FACE")
        face = max(
            faces,
            key=lambda item: float((item.bbox[2] - item.bbox[0]) * (item.bbox[3] - item.bbox[1])),
        )
        embedding = getattr(face, "normed_embedding", None)
        if embedding is None:
            embedding = np.asarray(face.embedding, dtype=np.float32)
            embedding /= max(1e-12, float(np.linalg.norm(embedding)))
        ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        return (
            np.asarray(embedding, dtype=np.float32),
            (time.perf_counter() - started) * 1_000.0,
            int(encoded.nbytes) if ok else int(image.nbytes),
        )


class TemplateStore:
    """Per-node Qdrant store with a JSON fallback for dependency-light tests."""

    def __init__(self, path: str | Path, role: str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = asyncio.Lock()
        self.mode = "json"
        self.client: Any = None
        self.models: Any = None
        self.collection = f"face_templates_{role}"
        try:
            from qdrant_client import QdrantClient, models

            self.models = models
            self.client = QdrantClient(path=str(self.path.parent / "qdrant"))
            if not self.client.collection_exists(self.collection):
                self.client.create_collection(
                    collection_name=self.collection,
                    vectors_config=models.VectorParams(size=512, distance=models.Distance.COSINE),
                )
            self.mode = "qdrant_local"
        except Exception:
            self.client = None
            self.models = None

    def _read(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        try:
            value = json.loads(self.path.read_text(encoding="utf-8"))
            return value if isinstance(value, list) else []
        except (OSError, json.JSONDecodeError):
            return []

    def _insert_unlocked(self, user_id: str, embedding: np.ndarray, pose: str) -> None:
        if self.client is not None:
            self.client.upsert(
                collection_name=self.collection,
                points=[self.models.PointStruct(
                    id=uuid4().hex,
                    vector=embedding.astype(np.float32).tolist(),
                    payload={"user_id": user_id, "pose": pose, "active": True},
                )],
                wait=True,
            )
            return
        values = self._read()
        values.append({
            "id": uuid4().hex,
            "user_id": user_id,
            "pose": pose,
            "embedding": base64.b64encode(embedding.astype(np.float32).tobytes()).decode("ascii"),
        })
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(values), encoding="utf-8")
        temporary.replace(self.path)

    async def add(self, user_id: str, embedding: np.ndarray, pose: str) -> None:
        async with self._lock:
            self._insert_unlocked(user_id, embedding, pose)

    def _search_unlocked(self, embedding: np.ndarray, limit: int = 5) -> list[dict[str, Any]]:
        if self.client is not None:
            active = self.models.Filter(must=[self.models.FieldCondition(key="active", match=self.models.MatchValue(value=True))])
            if hasattr(self.client, "query_points"):
                response = self.client.query_points(
                    collection_name=self.collection,
                    query=embedding.astype(np.float32).tolist(),
                    query_filter=active,
                    limit=limit,
                    with_payload=True,
                )
                points = response.points
            else:
                points = self.client.search(
                    collection_name=self.collection,
                    query_vector=embedding.astype(np.float32).tolist(),
                    query_filter=active,
                    limit=limit,
                    with_payload=True,
                )
            return [
                {"user_id": str((point.payload or {}).get("user_id", "unknown")), "score": float(point.score)}
                for point in points
            ]
        values = self._read()
        matches: list[dict[str, Any]] = []
        for value in values:
            try:
                candidate = _decode_embedding(str(value["embedding"]))
            except HTTPException:
                continue
            matches.append({
                "user_id": str(value.get("user_id", "unknown")),
                "score": float(np.dot(embedding, candidate)),
            })
        matches.sort(key=lambda item: item["score"], reverse=True)
        return matches[:limit]

    async def register_embeddings(
        self,
        user_id: str,
        embeddings: list[np.ndarray],
        poses: list[str],
        duplicate_threshold: float = DUPLICATE_FACE_THRESHOLD,
    ) -> dict[str, Any]:
        async with self._lock:
            for embedding in embeddings:
                best = self._search_unlocked(embedding, limit=1)
                if best and best[0]["score"] >= duplicate_threshold:
                    return {
                        "success": False,
                        "reason": "DUPLICATE_FACE",
                        "duplicate_user_id": best[0]["user_id"],
                    }
            for embedding, pose in zip(embeddings, poses):
                self._insert_unlocked(user_id, embedding, pose)
            return {"success": True, "reason": "REGISTERED"}

    async def search(self, embedding: np.ndarray, limit: int = 5) -> list[dict[str, Any]]:
        async with self._lock:
            return self._search_unlocked(embedding, limit)

    async def count(self) -> int:
        async with self._lock:
            if self.client is not None:
                return int(self.client.count(collection_name=self.collection, exact=True).count)
            return len(self._read())

    def _users_unlocked(self) -> list[dict[str, Any]]:
        if self.client is not None:
            users: dict[str, int] = {}
            offset: Any = None
            while True:
                points, next_offset = self.client.scroll(
                    collection_name=self.collection,
                    scroll_filter=None,
                    limit=256,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )
                for point in points:
                    user_id = str((point.payload or {}).get("user_id", "unknown"))
                    users[user_id] = users.get(user_id, 0) + 1
                if next_offset is None:
                    break
                offset = next_offset
            return [
                {"user_id": user_id, "template_count": count}
                for user_id, count in sorted(users.items(), key=lambda item: item[0].casefold())
            ]
        users: dict[str, int] = {}
        for value in self._read():
            user_id = str(value.get("user_id", "unknown"))
            users[user_id] = users.get(user_id, 0) + 1
        return [
            {"user_id": user_id, "template_count": count}
            for user_id, count in sorted(users.items(), key=lambda item: item[0].casefold())
        ]

    async def users(self) -> list[dict[str, Any]]:
        async with self._lock:
            return self._users_unlocked()

    async def delete_user(self, user_id: str) -> bool:
        normalized = user_id.strip()
        async with self._lock:
            if self.client is not None:
                user_filter = self.models.Filter(
                    must=[self.models.FieldCondition(
                        key="user_id",
                        match=self.models.MatchValue(value=normalized),
                    )],
                )
                selector = self.models.FilterSelector(filter=user_filter)
                self.client.delete(
                    collection_name=self.collection,
                    points_selector=selector,
                    wait=True,
                )
                return True
            values = self._read()
            retained = [value for value in values if str(value.get("user_id", "")) != normalized]
            temporary = self.path.with_suffix(".tmp")
            temporary.write_text(json.dumps(retained), encoding="utf-8")
            temporary.replace(self.path)
            return True

    def close(self) -> None:
        if self.client is not None and hasattr(self.client, "close"):
            self.client.close()


class NodeRuntime:
    def __init__(self, profile: NodeProfile, data_dir: str | Path) -> None:
        self.profile = profile
        self.resources = ResourceState(
            cpu_percent=profile.initial_cpu_percent,
            bandwidth_mbps=profile.bandwidth_mbps,
            rtt_ms=profile.rtt_ms,
            packet_loss_percent=profile.packet_loss_percent,
        )
        self.started_at = time.monotonic()
        self.active_tasks = 0
        self.waiting_tasks = 0
        self.completed_tasks = 0
        self.failed_tasks = 0
        self.queue_wait_total_ms = 0.0
        self.semaphore = asyncio.Semaphore(profile.max_concurrent_tasks)
        self.engine = EmbeddingEngine(profile.model_profile)
        self.store = TemplateStore(Path(data_dir) / "templates.json", profile.role)
        self._last_actual_cpu_percent = 0.0
        self._lock = asyncio.Lock()

    def actual_cpu_percent(self) -> tuple[float, str]:
        """Return measured host CPU usage; scenario CPU stays a simulation input."""
        if psutil is None:
            return self._last_actual_cpu_percent, "unavailable"
        try:
            # A short interval avoids psutil's first-call 0.0 sentinel while
            # keeping the one-second Android telemetry poll responsive.
            value = float(psutil.cpu_percent(interval=0.05))
            self._last_actual_cpu_percent = max(0.0, min(99.0, value))
            return self._last_actual_cpu_percent, "host_psutil"
        except Exception:
            return self._last_actual_cpu_percent, "unavailable"

    def _wave(self, value: float, scale: float, phase: float) -> float:
        return value * (1.0 + math.sin((time.monotonic() - self.started_at) * 0.75 + phase) * scale)

    def effective_resources(self) -> dict[str, Any]:
        r = self.resources
        if r.bandwidth_mode == "auto":
            bandwidth = max(0.1, self._wave(r.bandwidth_mbps, 0.08, 0.2))
        else:
            bandwidth = r.bandwidth_mbps
        if r.rtt_mode == "auto":
            rtt = max(0.0, self._wave(r.rtt_ms, 0.10, 1.1))
        else:
            rtt = r.rtt_ms
        if r.packet_loss_mode == "auto":
            loss = max(0.0, self._wave(r.packet_loss_percent, 0.15, 2.0))
        else:
            loss = r.packet_loss_percent
        return {
            "cpu_percent": max(0.0, min(99.0, r.cpu_percent)),
            "bandwidth_mbps": round(bandwidth, 3),
            "rtt_ms": round(rtt, 3),
            "packet_loss_percent": round(max(0.0, min(99.0, loss)), 4),
            "scenario": r.scenario,
            "cpu_mode": r.cpu_mode,
            "bandwidth_mode": r.bandwidth_mode,
            "rtt_mode": r.rtt_mode,
            "packet_loss_mode": r.packet_loss_mode,
        }

    def transfer_delay_ms(self, payload_bytes: int) -> float:
        network = self.effective_resources()
        bandwidth = max(0.1, float(network["bandwidth_mbps"]))
        loss = min(0.99, float(network["packet_loss_percent"]) / 100.0)
        return float(network["rtt_ms"] + (payload_bytes * 8 / (bandwidth * 1_000_000.0) * 1_000.0) / max(1e-9, 1.0 - loss))

    async def update_resources(self, request: ResourceRequest) -> dict[str, Any]:
        self.resources = ResourceState(**request.model_dump(), updated_at=time.monotonic())
        return self.effective_resources()

    async def process_image(self, image: np.ndarray) -> dict[str, Any]:
        payload_bytes = int(cv2.imencode(".jpg", image)[1].nbytes)
        if self.waiting_tasks >= self.profile.max_queue_size:
            self.failed_tasks += 1
            raise RuntimeError("QUEUE_FULL")
        queued_at = time.perf_counter()
        self.waiting_tasks += 1
        try:
            await self.semaphore.acquire()
        finally:
            self.waiting_tasks = max(0, self.waiting_tasks - 1)
        queue_ms = (time.perf_counter() - queued_at) * 1_000.0
        self.queue_wait_total_ms += queue_ms
        self.active_tasks += 1
        try:
            upload_ms = self.transfer_delay_ms(payload_bytes) if self.profile.role != "local" else 0.0
            await asyncio.sleep(min(5.0, upload_ms / 1_000.0))
            embedding, compute_ms, actual_payload = await self.engine.extract(image)
            return_bytes = int(embedding.nbytes)
            return_ms = self.transfer_delay_ms(return_bytes) if self.profile.role != "local" else 0.0
            await asyncio.sleep(min(5.0, return_ms / 1_000.0))
            self.completed_tasks += 1
            return {
                "embedding": embedding,
                "queue_ms": queue_ms,
                "compute_ms": compute_ms,
                "upload_ms": upload_ms,
                "return_ms": return_ms,
                "payload_bytes": actual_payload,
                "embedding_bytes": return_bytes,
            }
        except Exception:
            self.failed_tasks += 1
            raise
        finally:
            self.active_tasks = max(0, self.active_tasks - 1)
            self.semaphore.release()

    def state(self) -> dict[str, Any]:
        network = self.effective_resources()
        actual_cpu, cpu_source = self.actual_cpu_percent()
        return {
            "node_id": self.profile.node_id,
            "role": self.profile.role,
            "online": True,
            "model_profile": self.profile.model_profile,
            "model_pack": self.profile.model_pack,
            "cpu_usage_percent": actual_cpu,
            "configured_cpu_percent": network["cpu_percent"],
            "cpu_mode": network["cpu_mode"],
            "cpu_usage_source": cpu_source,
            "memory_usage_percent": self.profile.initial_memory_percent,
            "max_concurrent_tasks": self.profile.max_concurrent_tasks,
            "active_tasks": self.active_tasks,
            "waiting_tasks": self.waiting_tasks,
            "estimated_waiting_ms": round(self.waiting_tasks * 100.0 / self.profile.max_concurrent_tasks, 3),
            "upload_mbps": network["bandwidth_mbps"],
            "rtt_ms": network["rtt_ms"],
            "packet_loss_percent": network["packet_loss_percent"],
            "target_capacity_gcycles_per_s": self.profile.capacity_gcycles_per_s,
            "queue_capacity": self.profile.max_queue_size,
            "scenario": network["scenario"],
            "templates": None,
            "completed_tasks": self.completed_tasks,
            "failed_tasks": self.failed_tasks,
        }


def create_app(profile_path: str | Path | None = None, data_dir: str | Path | None = None) -> FastAPI:
    selected = Path(profile_path or os.getenv("EDGE_CLOUD_NODE_PROFILE", DEFAULT_PROFILE))
    profile = NodeProfile.load(selected)
    runtime = NodeRuntime(profile, data_dir or os.getenv("EDGE_CLOUD_NODE_DATA", str(ROOT / "artifacts" / f"node_{profile.role}")))
    mdns: Any = None
    mdns_info: Any = None

    app = FastAPI(title=f"EdgeCloud {profile.role.title()} Node", version="0.2.0")

    @app.on_event("startup")
    async def advertise_node() -> None:
        nonlocal mdns, mdns_info
        if os.getenv("EDGE_CLOUD_MDNS_ENABLED", "false").lower() not in {"1", "true", "yes"}:
            return
        advertise_ip = os.getenv("EDGE_CLOUD_ADVERTISE_IP", "").strip()
        if not advertise_ip:
            return
        try:
            from zeroconf import ServiceInfo, Zeroconf

            advertise_port = int(os.getenv("EDGE_CLOUD_ADVERTISE_PORT", "8000"))
            service_type = "_edgecloud._tcp.local."
            service_name = f"{profile.role}-{profile.node_id}.{service_type}"
            mdns = Zeroconf()
            mdns_info = ServiceInfo(
                service_type,
                service_name,
                addresses=[socket.inet_aton(advertise_ip)],
                port=advertise_port,
                properties={
                    b"role": profile.role.encode(),
                    b"node_id": profile.node_id.encode(),
                    b"model": profile.model_pack.encode(),
                },
            )
            mdns.register_service(mdns_info)
        except Exception:
            mdns = None
            mdns_info = None

    @app.on_event("shutdown")
    async def stop_advertising() -> None:
        nonlocal mdns, mdns_info
        if mdns is not None and mdns_info is not None:
            try:
                mdns.unregister_service(mdns_info)
                mdns.close()
            except Exception:
                pass
        mdns = None
        mdns_info = None
        runtime.store.close()

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"ok": True, "service": "edgecloud-node", **runtime.state()}

    @app.get("/profile")
    async def node_profile() -> dict[str, Any]:
        return {"profile": asdict(profile), "resources": runtime.effective_resources()}

    @app.get("/state")
    async def node_state() -> dict[str, Any]:
        value = runtime.state()
        value["templates"] = await runtime.store.count()
        return value

    @app.get("/metrics")
    async def metrics() -> dict[str, Any]:
        return await node_state()

    @app.get("/templates")
    async def templates() -> dict[str, Any]:
        return {
            "role": profile.role,
            "templates": await runtime.store.users(),
        }

    @app.delete("/templates")
    async def delete_templates(user_id: str = Query(min_length=1, max_length=80)) -> dict[str, Any]:
        deleted = await runtime.store.delete_user(user_id)
        return {
            "success": deleted,
            "reason": "DELETED" if deleted else "DELETE_FAILED",
            "role": profile.role,
            "user_id": user_id,
            "templates": await runtime.store.count(),
        }

    @app.post("/resources")
    async def resources(request: ResourceRequest) -> dict[str, Any]:
        return {"saved": True, "resources": await runtime.update_resources(request), "state": runtime.state()}

    @app.post("/scenario")
    async def scenario(request: ScenarioRequest) -> dict[str, Any]:
        resources_request = request.resources or ResourceRequest(scenario=request.name)
        resources_request.scenario = request.name
        return {"saved": True, "resources": await runtime.update_resources(resources_request), "state": runtime.state()}

    @app.post("/reset")
    async def reset() -> dict[str, Any]:
        await runtime.update_resources(ResourceRequest(
            cpu_percent=profile.initial_cpu_percent,
            bandwidth_mbps=profile.bandwidth_mbps,
            rtt_ms=profile.rtt_ms,
            packet_loss_percent=profile.packet_loss_percent,
            scenario="normal",
        ))
        return {"reset": True, "state": runtime.state()}

    @app.post("/register")
    async def register(request: RegisterRequest) -> dict[str, Any]:
        started = time.perf_counter()
        embeddings: list[np.ndarray] = []
        poses: list[str] = []
        for index, value in enumerate(request.images_base64):
            result = await runtime.process_image(_decode_image(value))
            embeddings.append(result["embedding"])
            poses.append(f"pose-{index + 1}")
        registration = await runtime.store.register_embeddings(request.user_id, embeddings, poses)
        if not registration["success"]:
            return {
                **registration,
                "node_id": profile.node_id,
                "role": profile.role,
                "model_profile": profile.model_profile,
                "elapsed_ms": (time.perf_counter() - started) * 1_000.0,
                "templates": await runtime.store.count(),
            }
        return {
            "success": True,
            "reason": "REGISTERED",
            "node_id": profile.node_id,
            "role": profile.role,
            "model_profile": profile.model_profile,
            "elapsed_ms": (time.perf_counter() - started) * 1_000.0,
            "templates": await runtime.store.count(),
        }

    @app.post("/register/embedding")
    async def register_embedding(request: EmbeddingRequest) -> dict[str, Any]:
        registration = await runtime.store.register_embeddings(
            request.user_id,
            [_decode_embedding(request.embedding_base64)],
            [request.pose],
        )
        return {**registration, "node_id": profile.node_id, "templates": await runtime.store.count()}

    @app.post("/login")
    async def login(request: ImageRequest) -> dict[str, Any]:
        started = time.perf_counter()
        try:
            result = await runtime.process_image(_decode_image(request.image_base64))
            matches = await runtime.store.search(result["embedding"])
        except RuntimeError as exc:
            reason = str(exc)
            status = 503 if reason in {"MODEL_UNAVAILABLE", "QUEUE_FULL"} else 422
            raise HTTPException(status_code=status, detail=reason) from exc
        best = matches[0] if matches else None
        success = bool(best and best["score"] >= request.threshold)
        return {
            "success": success,
            "reason": "IDENTIFIED" if success else ("LOW_MATCH_SCORE" if best else "NO_TEMPLATE"),
            "identity": best["user_id"] if success and best else None,
            "match_score": best["score"] if best else None,
            "threshold": request.threshold,
            "node_id": profile.node_id,
            "role": profile.role,
            "model_profile": profile.model_profile,
            "timing": {
                "queue_ms": result["queue_ms"],
                "node_compute_ms": result["compute_ms"],
                "upload_ms": result["upload_ms"],
                "return_ms": result["return_ms"],
                "node_total_ms": (time.perf_counter() - started) * 1_000.0,
            },
            "payload_bytes": result["payload_bytes"],
        }

    return app


app = create_app()


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
