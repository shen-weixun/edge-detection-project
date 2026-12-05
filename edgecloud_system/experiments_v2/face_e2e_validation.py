"""Small held-out real 1:N face-pipeline validation.

This is intentionally separate from the offloading simulator.  It runs the
three real InsightFace packs on identities not used by the calibration subset,
keeps no raw images, and reports only aggregate registration/login metrics.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import cv2

from edgecloud.e2_datasets import (
    FaceImageRecord,
    build_cross_dataset_pairs,
    build_verification_pairs,
    inspect_catalog,
    load_catalog,
    load_directory_records,
    load_explicit_pairs,
)
from edgecloud.face_auth import _embedding, _load_lfw, _to_bgr, load_face_benchmark
from edgecloud.face_auth import MODEL_PACKS


def _condition_from_path(path: str) -> str:
    stem = Path(path).stem
    match = re.search(r"__([^_]+(?:_[^_]+)*)__s(\d+)$", stem)
    if match:
        return f"{match.group(1)}_s{match.group(2)}"
    return "normal"


def _profile_validation(
    profile: str,
    people: Any,
    selected_targets: list[int],
    target_to_indices: dict[int, list[int]],
    threshold: float,
    max_images_per_identity: int,
) -> dict[str, Any]:
    try:
        from insightface.app import FaceAnalysis
    except ImportError as exc:  # pragma: no cover - optional dependency boundary
        raise RuntimeError("Install insightface and onnxruntime first") from exc

    model_pack = MODEL_PACKS[profile]
    app = FaceAnalysis(name=model_pack, providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(320, 320))
    embeddings: dict[int, list[np.ndarray]] = {}
    timings: list[float] = []
    expected = 0
    successes = 0
    payloads: list[int] = []
    for target in selected_targets:
        indices = target_to_indices[target][:max_images_per_identity]
        expected += len(indices)
        for index in indices:
            image = _to_bgr(people.images[index])
            started = time.perf_counter()
            embedding = _embedding(app, image)
            timings.append((time.perf_counter() - started) * 1_000.0)
            if embedding is not None:
                embeddings.setdefault(target, []).append(embedding)
                successes += 1

    templates: list[np.ndarray] = []
    template_targets: list[int] = []
    for target in selected_targets:
        values = embeddings.get(target, [])
        if len(values) >= 2:
            template = np.mean(np.asarray(values[:2]), axis=0)
            template /= max(1e-12, float(np.linalg.norm(template)))
            templates.append(template.astype(np.float32))
            template_targets.append(target)
    if len(templates) < 2:
        raise RuntimeError(f"Held-out validation produced fewer than two templates for {model_pack}")
    matrix = np.asarray(templates, dtype=np.float32)
    genuine_scores: list[float] = []
    impostor_scores: list[float] = []
    genuine_accepts = 0
    top1_correct = 0
    genuine_queries = 0
    for target in template_targets:
        values = embeddings[target]
        for query in values[2:]:
            scores = matrix @ query
            target_index = template_targets.index(target)
            best_index = int(np.argmax(scores))
            genuine_score = float(scores[target_index])
            genuine_scores.append(genuine_score)
            impostor_scores.extend(float(score) for i, score in enumerate(scores) if i != target_index)
            genuine_accepts += int(genuine_score >= threshold)
            top1_correct += int(best_index == target_index)
            genuine_queries += 1
    tar = genuine_accepts / max(1, genuine_queries)
    return {
        "profile": profile,
        "model_pack": model_pack,
        "verification_mode": "1:1 score pairs; 1:N Top-1 reported separately",
        "identity_count": len(template_targets),
        "expected_embedding_count": expected,
        "successful_embedding_count": successes,
        "registration_embedding_success_rate": successes / max(1, expected),
        "genuine_query_count": genuine_queries,
        "genuine_accept_rate": tar,
        "tar_1to1": tar,
        "frr_1to1": 1.0 - tar,
        "login_top1": top1_correct / max(1, genuine_queries),
        "impostor_pair_count": len(impostor_scores),
        "fmr": float(np.mean(np.asarray(impostor_scores) >= threshold)) if impostor_scores else float("nan"),
        "far_1to1": float(np.mean(np.asarray(impostor_scores) >= threshold)) if impostor_scores else float("nan"),
        "inference_mean_ms": float(np.mean(timings)),
        "detection_failure_rate": 1.0 - successes / max(1, expected),
        "threshold_from_calibration": threshold,
        "payload_note": "Raw images are not written; payload is represented by the calibration file.",
    }


def _profile_directory_validation(
    profile: str,
    dataset_id: str,
    records: list[Any],
    pairs: list[Any],
    threshold: float,
) -> dict[str, Any]:
    """Evaluate a directory-based dataset with the same 1:1 protocol as LFW."""

    try:
        from insightface.app import FaceAnalysis
    except ImportError as exc:  # pragma: no cover - optional dependency boundary
        raise RuntimeError("Install insightface and onnxruntime first") from exc

    model_pack = MODEL_PACKS[profile]
    app = FaceAnalysis(name=model_pack, providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(320, 320))
    unique_paths = sorted({path for pair in pairs for path in (pair.left, pair.right)})
    embeddings: dict[str, np.ndarray | None] = {}
    timings: list[float] = []
    embedding_errors = 0
    for path in unique_paths:
        image = cv2.imread(path, cv2.IMREAD_COLOR)
        if image is None:
            embeddings[path] = None
            continue
        started = time.perf_counter()
        try:
            embeddings[path] = _embedding(app, image)
        except Exception:
            # Some cross-pose or masked images can produce degenerate
            # landmarks.  A failed embedding is a measured detection failure,
            # not a reason to abort the entire dataset comparison.
            embeddings[path] = None
            embedding_errors += 1
        timings.append((time.perf_counter() - started) * 1_000.0)

    genuine_scores: list[float] = []
    impostor_scores: list[float] = []
    condition_scores: dict[str, dict[str, list[float]]] = {}
    condition_pair_counts: dict[str, int] = {}
    evaluated_pairs = 0
    for pair in pairs:
        condition = _condition_from_path(pair.right)
        condition_scores.setdefault(condition, {"genuine": [], "impostor": []})
        condition_pair_counts[condition] = condition_pair_counts.get(condition, 0) + 1
        left = embeddings.get(pair.left)
        right = embeddings.get(pair.right)
        if left is None or right is None:
            continue
        score = float(np.dot(left, right))
        if pair.label == "genuine":
            genuine_scores.append(score)
            condition_scores[condition]["genuine"].append(score)
        else:
            impostor_scores.append(score)
            condition_scores[condition]["impostor"].append(score)
        evaluated_pairs += 1

    genuine_accepts = sum(score >= threshold for score in genuine_scores)
    impostor_accepts = sum(score >= threshold for score in impostor_scores)
    genuine_count = len(genuine_scores)
    impostor_count = len(impostor_scores)
    tar = genuine_accepts / max(1, genuine_count)
    far = impostor_accepts / max(1, impostor_count)
    accuracy = (genuine_accepts + impostor_count - impostor_accepts) / max(1, genuine_count + impostor_count)
    condition_results: dict[str, Any] = {}
    for condition, score_groups in sorted(condition_scores.items()):
        condition_genuine = score_groups["genuine"]
        condition_impostor = score_groups["impostor"]
        condition_genuine_accepts = sum(score >= threshold for score in condition_genuine)
        condition_impostor_accepts = sum(score >= threshold for score in condition_impostor)
        condition_total = len(condition_genuine) + len(condition_impostor)
        condition_accuracy = float("nan") if condition_total == 0 else (condition_genuine_accepts + len(condition_impostor) - condition_impostor_accepts) / condition_total
        condition_tar = float("nan") if not condition_genuine else condition_genuine_accepts / len(condition_genuine)
        condition_far = float("nan") if not condition_impostor else condition_impostor_accepts / len(condition_impostor)
        condition_results[condition] = {
            "pair_count": condition_pair_counts.get(condition, condition_total),
            "evaluated_pair_count": condition_total,
            "genuine_pair_count": len(condition_genuine),
            "impostor_pair_count": len(condition_impostor),
            "accuracy": condition_accuracy,
            "tar_1to1": condition_tar,
            "frr_1to1": float("nan") if not condition_genuine else 1.0 - condition_tar,
            "far_1to1": condition_far,
        }
    return {
        "dataset_id": dataset_id,
        "profile": profile,
        "model_pack": model_pack,
        "verification_mode": "1:1 score pairs",
        "image_count": len(unique_paths),
        "successful_embedding_count": sum(value is not None for value in embeddings.values()),
        "embedding_error_count": embedding_errors,
        "detection_failure_rate": 1.0 - sum(value is not None for value in embeddings.values()) / max(1, len(unique_paths)),
        "pair_count": len(pairs),
        "evaluated_pair_count": evaluated_pairs,
        "genuine_pair_count": genuine_count,
        "impostor_pair_count": impostor_count,
        "accuracy": accuracy,
        "tar_1to1": tar,
        "frr_1to1": 1.0 - tar,
        "far_1to1": far,
        "inference_mean_ms": float(np.mean(timings)) if timings else float("nan"),
        "conditions": condition_results,
        "threshold_from_lfw_calibration": threshold,
        "payload_note": "Raw images are not written; only aggregate verification metrics are reported.",
    }


def validate(
    data_home: str | Path,
    benchmark_path: str | Path,
    max_identities: int = 5,
    max_images_per_identity: int = 6,
    calibration_identity_count: int = 20,
    dataset_catalog_path: str | Path = "configs/e2_datasets.json",
    dataset_root: str | Path | None = None,
    dataset_ids: list[str] | None = None,
    max_pairs_per_label: int = 300,
) -> dict[str, Any]:
    people = _load_lfw(data_home, min_faces_per_person=10)
    target_to_indices: dict[int, list[int]] = {}
    for index, target in enumerate(people.target):
        target_to_indices.setdefault(int(target), []).append(index)
    eligible = [target for target, indices in sorted(target_to_indices.items()) if len(indices) >= 4]
    selected_targets = eligible[calibration_identity_count : calibration_identity_count + max_identities]
    if len(selected_targets) < max_identities:
        raise RuntimeError(f"Only {len(selected_targets)} held-out identities were available")
    benchmark = load_face_benchmark(benchmark_path)
    profiles = {
        profile: _profile_validation(
            profile,
            people,
            selected_targets,
            target_to_indices,
            float(benchmark["profiles"][profile]["threshold"]),
            max_images_per_identity,
        )
        for profile in MODEL_PACKS
    }
    catalog = load_catalog(dataset_catalog_path)
    statuses = inspect_catalog(dataset_catalog_path, dataset_root)
    selected_dataset_ids = set(dataset_ids or [status.dataset_id for status in statuses if status.available])
    datasets: dict[str, Any] = {"lfw": {"kind": "lfw_people", "profiles": profiles}}
    data_root_path = Path(dataset_root or catalog.get("data_root", "artifacts/face_data"))
    for status in statuses:
        if status.dataset_id == "lfw" or status.dataset_id not in selected_dataset_ids or not status.available:
            continue
        item = next(item for item in catalog["datasets"] if item["id"] == status.dataset_id)
        records = load_directory_records(
            status.dataset_id,
            data_root_path / str(item["relative_root"]),
            item.get("expected_extensions", []),
        )
        if item.get("loader") == "explicit_pairs_csv":
            pairs = load_explicit_pairs(
                status.dataset_id,
                data_root_path / str(item["relative_root"]),
                str(item["pair_file"]),
                max_pairs_per_label=max_pairs_per_label,
            )
            pair_protocol = "dataset-provided explicit verification pairs"
        else:
            pairs = build_verification_pairs(
                records,
                max_genuine_per_subset=max_pairs_per_label,
                max_impostor_per_subset=max_pairs_per_label,
            )
            pair_protocol = "same-subset labelled pairs"
        if status.dataset_id == "oodface":
            clean_root = data_root_path / "lfw_home" / "lfw_funneled"
            clean_records = load_directory_records("lfw", clean_root, [".jpg", ".jpeg", ".png"])
            clean_records = [
                FaceImageRecord(record.dataset_id, "clean", record.identity.replace("_", " "), record.path)
                for record in clean_records
            ]
            condition_groups: dict[str, list[Any]] = {}
            for record in records:
                condition_groups.setdefault(_condition_from_path(record.path), []).append(record)
            pairs = []
            for condition in sorted(condition_groups):
                pairs.extend(build_cross_dataset_pairs(
                    clean_records,
                    condition_groups[condition],
                    max_genuine=max_pairs_per_label,
                    max_impostor=max_pairs_per_label,
                ))
            pair_protocol = "clean LFW registration template -> LFW-C degraded query"
        datasets[status.dataset_id] = {
            "kind": "directory_pairs",
            "pair_protocol": pair_protocol,
            "record_count": len(records),
            "pair_count": len(pairs),
            "profiles": {
                profile: _profile_directory_validation(
                    profile,
                    status.dataset_id,
                    records,
                    pairs,
                    float(benchmark["profiles"][profile]["threshold"]),
                )
                for profile in MODEL_PACKS
            },
        }
    return {
        "dataset": benchmark.get("dataset", {}),
        "dataset_catalog": str(dataset_catalog_path),
        "dataset_statuses": [status.as_dict() for status in statuses],
        "datasets": datasets,
        "holdout": {
            "identity_selection": "eligible identities after calibration subset",
            "calibration_identity_count": calibration_identity_count,
            "identity_count": max_identities,
            "images_per_identity": max_images_per_identity,
            "raw_images_written": False,
        },
        "profiles": profiles,
        "interpretation": "This is a held-out real embedding validation with 1:1 score-pair metrics. Directory datasets use thresholds calibrated on the LFW calibration subset; it is not a camera/network end-to-end deployment benchmark.",
    }


def write_outputs(result: dict[str, Any], output_dir: str | Path) -> tuple[Path, Path]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    json_path = output / "face_e2e_validation.json"
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    with (output / "face_e2_dataset_status.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        fields = ["dataset_id", "name_zh", "role", "scenario", "available", "file_count", "note"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for item in result["dataset_statuses"]:
            writer.writerow({field: item.get(field, "") for field in fields})
    with (output / "face_e2_condition_metrics.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        fields = [
            "dataset_id", "profile", "model_pack", "condition", "pair_count",
            "evaluated_pair_count", "genuine_pair_count", "impostor_pair_count",
            "accuracy", "tar_1to1", "frr_1to1", "far_1to1",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for dataset_id, dataset in result["datasets"].items():
            for profile, item in dataset["profiles"].items():
                conditions = item.get("conditions", {}) or {"normal": {
                    "pair_count": item.get("genuine_query_count", item.get("evaluated_pair_count", 0)),
                    "accuracy": item.get("accuracy", item.get("tar_1to1", 0.0)),
                    "tar_1to1": item.get("tar_1to1", 0.0),
                    "frr_1to1": item.get("frr_1to1", 0.0),
                    "far_1to1": item.get("far_1to1", item.get("fmr", 0.0)),
                }}
                for condition, metrics in conditions.items():
                    writer.writerow({
                        "dataset_id": dataset_id,
                        "profile": profile,
                        "model_pack": item["model_pack"],
                        "condition": condition,
                        **{key: metrics.get(key, "") for key in fields[4:]},
                    })
    lines = [
        "# 真實 1:1／1:N 人臉 pipeline 驗證",
        "",
        "這是使用真實 InsightFace 模型的獨立 1:1 驗證；不寫出原始影像。LFW 提供正常環境基準，已取得且納入本次執行的 OODFace／CPLFW 等資料使用同一套正負配對流程；尚未取得的資料會在狀態表標示。所有推論時間只報平均值，不使用 P95 或 P99。",
        "",
        f"- 保留身份數：`{result['holdout']['identity_count']}`",
        f"- 每人影像上限：`{result['holdout']['images_per_identity']}`",
        "",
        "| 資料集 | 模型 | 影像 embedding 成功率 | 配對數 | Accuracy | TAR | FRR | FAR | 平均推論時間（毫秒） |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for dataset_id, dataset in result["datasets"].items():
        for profile, item in dataset["profiles"].items():
            success_rate = item.get("registration_embedding_success_rate", 0.0)
            if "successful_embedding_count" in item:
                denominator = item.get("image_count", item.get("expected_embedding_count", 0))
                success_rate = item["successful_embedding_count"] / max(1, denominator)
            lines.append(
                f"| {dataset_id} | {item['model_pack']}（{profile}） | {success_rate:.3f} | "
                f"{item.get('evaluated_pair_count', item.get('genuine_query_count', 0))} | "
                f"{item.get('accuracy', item.get('tar_1to1', 0.0)):.3f} | {item['tar_1to1']:.3f} | "
                f"{item['frr_1to1']:.3f} | {item.get('far_1to1', item.get('fmr', 0.0)):.3f} | "
                f"{item['inference_mean_ms']:.2f} |"
            )
    for dataset_id, dataset in result["datasets"].items():
        if not any(item.get("conditions") for item in dataset["profiles"].values()):
            continue
        lines += [
            "",
            f"## {dataset_id} 各情境品質",
            "",
            "| 情境 | 模型 | 建立配對 | 有效評估 | Genuine | Impostor | Accuracy | TAR | FRR | FAR |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for profile, item in dataset["profiles"].items():
            for condition, metrics in sorted(item.get("conditions", {}).items()):
                lines.append(
                    f"| {condition} | {item['model_pack']}（{profile}） | {metrics['pair_count']} | "
                    f"{metrics.get('evaluated_pair_count', '')} | {metrics.get('genuine_pair_count', '')} | "
                    f"{metrics.get('impostor_pair_count', '')} | {metrics['accuracy']:.3f} | "
                    f"{metrics['tar_1to1']:.3f} | "
                    f"{metrics['frr_1to1']:.3f} | {metrics['far_1to1']:.3f} |"
                )
    lines += ["", "## 資料集狀態", ""]
    for status in result["dataset_statuses"]:
        state = "可用" if status["available"] else "待取得"
        lines.append(f"- `{status['dataset_id']}`：{state}；{status['note']}")
    lines += [
        "",
        "## 限制",
        "",
        "- 這不是手機相機、真實網路或正式 Qdrant service 的端到端測試。",
        "- 這些資料集不能替代目標使用者族群、liveness 與正式相機部署測試。",
        "- OODFace LFW-C 若由本專案產生，必須以產生器 manifest 一起保存，不能寫成完整官方 30 情境結果。",
    ]
    report_path = output / "face_e2e_validation_中文.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, report_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Run held-out real InsightFace 1:N validation")
    parser.add_argument("--data-home", default="artifacts/face_data")
    parser.add_argument("--benchmark", default="configs/face_benchmark.json")
    parser.add_argument("--output", default="experiments_v2/results/face_e2e_validation")
    parser.add_argument("--max-identities", type=int, default=5)
    parser.add_argument("--max-images-per-identity", type=int, default=6)
    parser.add_argument("--calibration-identity-count", type=int, default=20)
    parser.add_argument("--dataset-catalog", default="configs/e2_datasets.json")
    parser.add_argument("--dataset-root", default=None)
    parser.add_argument("--dataset-ids", default=None, help="Comma-separated ids; default evaluates every available directory dataset")
    parser.add_argument("--max-pairs-per-label", type=int, default=300)
    args = parser.parse_args()
    result = validate(
        args.data_home,
        args.benchmark,
        args.max_identities,
        args.max_images_per_identity,
        args.calibration_identity_count,
        args.dataset_catalog,
        args.dataset_root,
        [value.strip() for value in args.dataset_ids.split(",") if value.strip()] if args.dataset_ids else None,
        args.max_pairs_per_label,
    )
    paths = write_outputs(result, args.output)
    print(f"FACE_E2E_JSON={paths[0]}")
    print(f"FACE_E2E_REPORT={paths[1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
