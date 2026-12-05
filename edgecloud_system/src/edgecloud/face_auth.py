"""Real face-embedding benchmark and 1:N identification primitives.

The offloading simulator never stores raw images.  This module is the small
boundary between a real InsightFace/ArcFace benchmark and the simulator: it
downloads the research model packs, extracts embeddings from LFW, calibrates
model/payload/inference profiles, and writes only anonymised aggregate values.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import json
from pathlib import Path
import time
from typing import Any, Iterable

import cv2
import numpy as np


MODEL_PACKS: dict[str, str] = {
    "small": "buffalo_sc",
    "medium": "buffalo_s",
    "large": "buffalo_l",
}


@dataclass(frozen=True)
class FaceProfileBenchmark:
    profile: str
    model_pack: str
    embedding_dim: int
    input_size_bytes: int
    output_size_bytes: int
    inference_p50_ms: float
    inference_p95_ms: float
    capture_preprocess_p50_ms: float
    database_search_ms_by_registry: dict[str, float]
    database_write_ms: float
    threshold: float
    tar: float
    fmr: float
    fnmr: float
    identification_top1: float
    registry_size: int
    genuine_query_count: int
    impostor_pair_count: int
    reference_capacity_cycles_per_s: float = 2.0e9

    @property
    def compute_cycles(self) -> float:
        """Map measured CPU inference to the simulator's cycle abstraction."""

        return self.inference_p50_ms / 1_000.0 * self.reference_capacity_cycles_per_s

    def as_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["compute_cycles"] = self.compute_cycles
        return value


def _load_lfw(data_home: str | Path, min_faces_per_person: int = 10):
    from sklearn.datasets import fetch_lfw_people

    return fetch_lfw_people(
        data_home=str(data_home),
        min_faces_per_person=min_faces_per_person,
        color=True,
        resize=1.0,
        download_if_missing=True,
    )


def _to_bgr(image: np.ndarray) -> np.ndarray:
    rgb = np.asarray(np.clip(image, 0.0, 1.0) * 255.0, dtype=np.uint8)
    # Keep the official LFW crop geometry.  Upscaling this already-cropped
    # image makes SCRFD miss faces in some model packs; a later camera adapter
    # can benchmark its native 640x480 frame separately.
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _jpeg_size(image: np.ndarray) -> int:
    ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        raise RuntimeError("Unable to encode LFW image as JPEG")
    return int(encoded.nbytes)


def _embedding(app: Any, image: np.ndarray) -> np.ndarray | None:
    faces = app.get(image, max_num=1)
    if not faces:
        return None
    face = max(faces, key=lambda item: float((item.bbox[2] - item.bbox[0]) * (item.bbox[3] - item.bbox[1])))
    embedding = getattr(face, "normed_embedding", None)
    if embedding is None:
        embedding = np.asarray(face.embedding, dtype=np.float32)
        embedding /= max(1e-12, float(np.linalg.norm(embedding)))
    return np.asarray(embedding, dtype=np.float32)


def _measure_search_ms(templates: np.ndarray, query: np.ndarray, sizes: Iterable[int]) -> dict[str, float]:
    rng = np.random.default_rng(20261128)
    result: dict[str, float] = {}
    dim = templates.shape[1]
    for size in sizes:
        if size <= len(templates):
            matrix = templates[:size]
        else:
            extra = rng.normal(size=(size - len(templates), dim)).astype(np.float32)
            extra /= np.linalg.norm(extra, axis=1, keepdims=True).clip(min=1e-12)
            matrix = np.vstack([templates, extra])
        timings: list[float] = []
        for _ in range(20):
            started = time.perf_counter()
            _ = matrix @ query
            timings.append((time.perf_counter() - started) * 1_000.0)
        # A lower bound keeps the simulator from treating vector-store work as
        # literally zero when NumPy finishes below the timer resolution.
        result[str(size)] = round(max(0.20, float(np.percentile(timings, 50))), 4)
    return result


def benchmark_profile(
    profile: str,
    people: Any,
    max_identities: int = 20,
    max_images_per_identity: int = 6,
) -> FaceProfileBenchmark:
    try:
        from insightface.app import FaceAnalysis
    except ImportError as exc:  # pragma: no cover - optional dependency boundary
        raise RuntimeError("Install insightface and onnxruntime first") from exc

    model_pack = MODEL_PACKS[profile]
    app = FaceAnalysis(name=model_pack, providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(320, 320))

    target_to_indices: dict[int, list[int]] = {}
    for index, target in enumerate(people.target):
        target_to_indices.setdefault(int(target), []).append(index)
    selected_targets = [
        target for target, indices in sorted(target_to_indices.items())
        if len(indices) >= 4
    ][:max_identities]

    embeddings: dict[int, list[np.ndarray]] = {}
    inference_ms: list[float] = []
    payload_sizes: list[int] = []
    preprocess_ms: list[float] = []
    for target in selected_targets:
        for index in target_to_indices[target][:max_images_per_identity]:
            started = time.perf_counter()
            image = _to_bgr(people.images[index])
            preprocess_ms.append((time.perf_counter() - started) * 1_000.0)
            payload_sizes.append(_jpeg_size(image))
            started = time.perf_counter()
            embedding = _embedding(app, image)
            elapsed = (time.perf_counter() - started) * 1_000.0
            if embedding is None:
                continue
            inference_ms.append(elapsed)
            embeddings.setdefault(target, []).append(embedding)

    usable = {target: values for target, values in embeddings.items() if len(values) >= 3}
    if len(usable) < 3:
        raise RuntimeError(f"Only {len(usable)} usable identities for {model_pack}")

    templates: list[np.ndarray] = []
    target_order: list[int] = []
    genuine_scores: list[float] = []
    impostor_scores: list[float] = []
    top1_correct = 0
    genuine_queries = 0
    for target, values in sorted(usable.items()):
        template = np.mean(np.asarray(values[:2]), axis=0)
        template /= max(1e-12, float(np.linalg.norm(template)))
        templates.append(template.astype(np.float32))
        target_order.append(target)
    template_matrix = np.asarray(templates, dtype=np.float32)
    for target, values in sorted(usable.items()):
        target_index = target_order.index(target)
        for query in values[2:]:
            scores = template_matrix @ query
            best_index = int(np.argmax(scores))
            genuine_scores.append(float(scores[target_index]))
            impostor_scores.extend(float(score) for i, score in enumerate(scores) if i != target_index)
            genuine_queries += 1
            top1_correct += int(best_index == target_index)

    if not genuine_scores or not impostor_scores:
        raise RuntimeError("Insufficient genuine/impostor pairs for face calibration")
    threshold = float(np.percentile(np.asarray(impostor_scores), 99.0))
    threshold = min(0.99, max(0.10, threshold))
    tar = float(np.mean(np.asarray(genuine_scores) >= threshold))
    fmr = float(np.mean(np.asarray(impostor_scores) >= threshold))
    fnmr = 1.0 - tar
    registry_size = len(template_matrix)
    sizes = (registry_size, 100, 500, 1_000, 5_000)
    search_ms = _measure_search_ms(template_matrix, template_matrix[0], sizes)
    return FaceProfileBenchmark(
        profile=profile,
        model_pack=model_pack,
        embedding_dim=int(template_matrix.shape[1]),
        input_size_bytes=int(round(float(np.median(payload_sizes)))),
        output_size_bytes=int(template_matrix.shape[1] * 4),
        inference_p50_ms=float(np.percentile(inference_ms, 50)),
        inference_p95_ms=float(np.percentile(inference_ms, 95)),
        capture_preprocess_p50_ms=float(np.percentile(preprocess_ms, 50)),
        database_search_ms_by_registry=search_ms,
        database_write_ms=4.0,
        threshold=threshold,
        tar=tar,
        fmr=fmr,
        fnmr=fnmr,
        identification_top1=top1_correct / max(1, genuine_queries),
        registry_size=registry_size,
        genuine_query_count=genuine_queries,
        impostor_pair_count=len(impostor_scores),
    )


def build_face_benchmark(
    output: str | Path,
    data_home: str | Path = "artifacts/face_data",
    max_identities: int = 20,
    max_images_per_identity: int = 6,
) -> Path:
    people = _load_lfw(data_home)
    profiles = {
        name: benchmark_profile(name, people, max_identities, max_images_per_identity)
        for name in MODEL_PACKS
    }
    payload = {
        "dataset": {
            "name": "Labeled Faces in the Wild (LFW)",
            "loader": "sklearn.datasets.fetch_lfw_people",
            "min_faces_per_person": 10,
            "max_identities": max_identities,
            "max_images_per_identity": max_images_per_identity,
            "raw_images_written_to_results": False,
        },
        "profiles": {name: value.as_dict() for name, value in profiles.items()},
        "notes": [
            "Embedding, threshold, FAR/FNMR and top-1 values come from the selected LFW subset.",
            "compute_cycles maps measured buffalo_sc/buffalo_s/buffalo_l CPU inference to a 2 Gcycle/s reference CPU.",
            "Cloud vector search is represented by the measured NumPy cosine-search calibration and registry-size interpolation.",
            "InsightFace model packs are released for non-commercial research use; verify licensing before deployment.",
        ],
    }
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def load_face_benchmark(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)

