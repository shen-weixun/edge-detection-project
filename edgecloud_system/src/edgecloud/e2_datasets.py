"""Dataset registry and audit helpers for the E2 face-verification study.

This module deliberately separates *dataset availability* from *measured
results*.  A dataset that is listed in the protocol but is not present locally
is reported as ``待取得``; no synthetic metrics are created for it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Iterable


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".pgm", ".webp"}


@dataclass(frozen=True)
class DatasetStatus:
    dataset_id: str
    name_zh: str
    role: str
    scenario: str
    loader: str
    root: str
    available: bool
    file_count: int
    matched_extensions: tuple[str, ...]
    expected_subsets: tuple[str, ...]
    required_subsets: tuple[str, ...]
    missing_subsets: tuple[str, ...]
    missing_required_subsets: tuple[str, ...]
    source_url: str
    paper_url: str
    license_note: str
    required_for_full_e2: bool
    note: str

    def as_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["matched_extensions"] = list(self.matched_extensions)
        value["expected_subsets"] = list(self.expected_subsets)
        value["required_subsets"] = list(self.required_subsets)
        value["missing_subsets"] = list(self.missing_subsets)
        value["missing_required_subsets"] = list(self.missing_required_subsets)
        return value


@dataclass(frozen=True)
class FaceImageRecord:
    dataset_id: str
    subset: str
    identity: str
    path: str


@dataclass(frozen=True)
class VerificationPair:
    dataset_id: str
    subset: str
    label: str
    left: str
    right: str
    identity_left: str
    identity_right: str


def load_catalog(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload.get("datasets"), list) or not payload["datasets"]:
        raise ValueError("E2 dataset catalog must contain a non-empty datasets list")
    return payload


def _image_files(root: Path, extensions: Iterable[str]) -> list[Path]:
    allowed = {str(value).lower() for value in extensions}
    if not root.is_dir():
        return []
    return sorted(
        path for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in allowed
    )


def inspect_catalog(catalog_path: str | Path, data_root: str | Path | None = None) -> list[DatasetStatus]:
    catalog = load_catalog(catalog_path)
    root = Path(data_root or catalog.get("data_root", "artifacts/face_data"))
    statuses: list[DatasetStatus] = []
    for item in catalog["datasets"]:
        dataset_root = root / str(item["relative_root"])
        expected_subsets = tuple(str(value) for value in item.get("expected_subsets", []))
        required_subsets = tuple(str(value) for value in item.get("required_subsets", expected_subsets))
        files = _image_files(dataset_root, item.get("expected_extensions", IMAGE_EXTENSIONS))
        relative_parts = {
            part.casefold()
            for path in files
            for part in path.relative_to(dataset_root).parts
        }
        matched_subsets = tuple(value for value in expected_subsets if value.casefold() in relative_parts)
        missing_subsets = tuple(value for value in expected_subsets if value not in matched_subsets)
        matched_required_subsets = tuple(value for value in required_subsets if value.casefold() in relative_parts)
        missing_required_subsets = tuple(value for value in required_subsets if value not in matched_required_subsets)
        available = bool(files) and not missing_required_subsets
        if not dataset_root.exists():
            note = "待取得：資料夾不存在"
        elif not files:
            note = "待取得：資料夾存在但沒有可辨識的影像檔"
        elif missing_required_subsets:
            note = f"部分資料存在，缺少核心子集：{', '.join(missing_required_subsets)}"
        elif missing_subsets:
            note = f"核心子集可用，但建議子集尚缺：{', '.join(missing_subsets)}"
        else:
            note = "可用：已找到影像檔"
        statuses.append(
            DatasetStatus(
                dataset_id=str(item["id"]),
                name_zh=str(item["name_zh"]),
                role=str(item["role"]),
                scenario=str(item["scenario"]),
                loader=str(item["loader"]),
                root=str(dataset_root),
                available=available,
                file_count=len(files),
                matched_extensions=tuple(sorted({path.suffix.lower() for path in files})),
                expected_subsets=expected_subsets,
                required_subsets=required_subsets,
                missing_subsets=missing_subsets,
                missing_required_subsets=missing_required_subsets,
                source_url=str(item.get("source_url", "")),
                paper_url=str(item.get("paper_url", "")),
                license_note=str(item.get("license_note", "")),
                required_for_full_e2=bool(item.get("required_for_full_e2", False)),
                note=note,
            )
        )
    return statuses


def _relative_parts(path: Path, root: Path) -> tuple[str, ...]:
    return tuple(value for value in path.relative_to(root).parts if value)


def load_directory_records(
    dataset_id: str,
    root: str | Path,
    extensions: Iterable[str] = IMAGE_EXTENSIONS,
) -> list[FaceImageRecord]:
    """Load a tolerant ``subset/identity/image`` directory layout.

    If the dataset has no subset directory, ``default`` is used.  For deeper
    paths, the first directory is treated as subset and the second as identity;
    this keeps the protocol stable across OODFace/CPLFW/RMFRD packaging styles.
    """

    dataset_root = Path(root)
    records: list[FaceImageRecord] = []
    for image_path in _image_files(dataset_root, extensions):
        parts = _relative_parts(image_path, dataset_root)
        directories = parts[:-1]
        if len(directories) >= 2:
            subset, identity = directories[0], directories[1]
        elif len(directories) == 1:
            subset, identity = "default", directories[0]
        else:
            subset, identity = "default", image_path.stem
        records.append(FaceImageRecord(dataset_id, subset, identity, str(image_path)))
    return records


def build_verification_pairs(
    records: Iterable[FaceImageRecord],
    max_genuine_per_subset: int = 3000,
    max_impostor_per_subset: int = 3000,
) -> list[VerificationPair]:
    """Build deterministic genuine/impostor pairs from labelled image paths.

    This is a preparation helper only; it does not run a face model.  Pair
    construction is deterministic and keeps pairs inside the same subset so a
    condition is not accidentally compared with another condition.
    """

    from itertools import combinations

    grouped: dict[tuple[str, str], list[FaceImageRecord]] = {}
    for record in records:
        grouped.setdefault((record.subset, record.identity), []).append(record)
    by_subset: dict[str, list[tuple[str, list[FaceImageRecord]]]] = {}
    for (subset, identity), values in sorted(grouped.items()):
        by_subset.setdefault(subset, []).append((identity, sorted(values, key=lambda item: item.path)))

    pairs: list[VerificationPair] = []
    for subset, identities in sorted(by_subset.items()):
        genuine_count = 0
        for identity, values in identities:
            for left, right in combinations(values, 2):
                if genuine_count >= max_genuine_per_subset:
                    break
                pairs.append(VerificationPair(
                    left.dataset_id, subset, "genuine", left.path, right.path,
                    identity, identity,
                ))
                genuine_count += 1
            if genuine_count >= max_genuine_per_subset:
                break
        impostor_count = 0
        for left_index, (left_identity, left_values) in enumerate(identities):
            if impostor_count >= max_impostor_per_subset:
                break
            for right_identity, right_values in identities[left_index + 1:]:
                for left in left_values[:1]:
                    for right in right_values[:1]:
                        if impostor_count >= max_impostor_per_subset:
                            break
                        pairs.append(VerificationPair(
                            left.dataset_id, subset, "impostor", left.path, right.path,
                            left_identity, right_identity,
                        ))
                        impostor_count += 1
                    if impostor_count >= max_impostor_per_subset:
                        break
    return pairs


def build_cross_dataset_pairs(
    reference_records: Iterable[FaceImageRecord],
    query_records: Iterable[FaceImageRecord],
    max_genuine: int = 3000,
    max_impostor: int = 3000,
) -> list[VerificationPair]:
    """Pair clean registration images with condition-specific query images."""

    from itertools import combinations

    references: dict[str, list[FaceImageRecord]] = {}
    queries: dict[str, list[FaceImageRecord]] = {}
    for record in reference_records:
        references.setdefault(record.identity, []).append(record)
    for record in query_records:
        queries.setdefault(record.identity, []).append(record)
    identities = sorted(set(references) & set(queries))
    pairs: list[VerificationPair] = []
    for identity in identities:
        for reference in sorted(references[identity], key=lambda item: item.path)[:1]:
            for query in sorted(queries[identity], key=lambda item: item.path):
                if sum(pair.label == "genuine" for pair in pairs) >= max_genuine:
                    break
                pairs.append(VerificationPair(
                    query.dataset_id,
                    query.subset,
                    "genuine",
                    reference.path,
                    query.path,
                    identity,
                    identity,
                ))
    impostor_pairs = 0
    for reference_identity, query_identity in combinations(identities, 2):
        if impostor_pairs >= max_impostor:
            break
        reference = sorted(references[reference_identity], key=lambda item: item.path)[0]
        query = sorted(queries[query_identity], key=lambda item: item.path)[0]
        pairs.append(VerificationPair(
            query.dataset_id,
            query.subset,
            "impostor",
            reference.path,
            query.path,
            reference_identity,
            query_identity,
        ))
        impostor_pairs += 1
    return pairs


def load_explicit_pairs(
    dataset_id: str,
    root: str | Path,
    pair_file: str | Path,
    max_pairs_per_label: int | None = None,
    folds: set[int] | None = None,
) -> list[VerificationPair]:
    """Load a dataset-provided verification protocol, without rebuilding pairs."""

    import csv

    dataset_root = Path(root)
    csv_path = dataset_root / pair_file
    if not csv_path.is_file():
        raise FileNotFoundError(f"Explicit pair file not found: {csv_path}")

    def resolve_image_path(raw_path: str) -> Path:
        """Resolve pair paths across common dataset-card packaging layouts."""

        candidate = Path(raw_path)
        if candidate.is_absolute():
            return candidate
        candidates = [
            dataset_root / candidate,
            dataset_root / "train" / candidate,
            dataset_root / "test" / candidate,
            dataset_root / "val" / candidate,
        ]
        for path in candidates:
            if path.is_file():
                return path
        # Keep the first candidate for a useful missing-file diagnostic.
        return candidates[0]

    pairs: list[VerificationPair] = []
    label_counts = {"genuine": 0, "impostor": 0}
    with csv_path.open("r", newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            if folds and int(row.get("fold_id", 0)) not in folds:
                continue
            label = "genuine" if str(row.get("is_same", "0")).lower() in {"1", "true", "yes"} else "impostor"
            if max_pairs_per_label is not None and label_counts[label] >= max_pairs_per_label:
                continue
            left = resolve_image_path(str(row["image_a_path"]))
            right = resolve_image_path(str(row["image_b_path"]))
            left_name = Path(str(row.get("image_a", left.name))).stem.rsplit("_", 1)[0]
            right_name = Path(str(row.get("image_b", right.name))).stem.rsplit("_", 1)[0]
            pairs.append(VerificationPair(
                dataset_id,
                "official_pairs",
                label,
                str(left),
                str(right),
                left_name,
                right_name,
            ))
            label_counts[label] += 1
    return pairs


def write_inventory(
    catalog_path: str | Path,
    output_dir: str | Path,
    data_root: str | Path | None = None,
) -> tuple[Path, Path]:
    statuses = inspect_catalog(catalog_path, data_root)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    json_path = output / "e2_dataset_inventory.json"
    json_path.write_text(
        json.dumps({
            "catalog": str(Path(catalog_path)),
            "data_root": str(data_root or load_catalog(catalog_path).get("data_root", "artifacts/face_data")),
            "statuses": [status.as_dict() for status in statuses],
            "available_required_count": sum(status.available and status.required_for_full_e2 for status in statuses),
            "required_count": sum(status.required_for_full_e2 for status in statuses),
            "full_e2_ready": all(status.available for status in statuses if status.required_for_full_e2),
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    lines = [
        "# E2 資料集盤點",
        "",
        "本檔只記錄本機資料集是否存在，不會替未下載資料集產生任何實驗結果。",
        "",
        "| 資料集 | 情境 | 角色 | 狀態 | 影像數 | 是否為完整 E2 必要資料 |",
        "|---|---|---|---|---:|---|",
    ]
    for status in statuses:
        state = "可用" if status.available else "待取得"
        lines.append(
            f"| {status.name_zh} | {status.scenario} | {status.role} | {state} | "
            f"{status.file_count} | {'是' if status.required_for_full_e2 else '否'} |"
        )
        if not status.available:
            lines.append(f"\n> {status.dataset_id}：{status.note}。來源：[資料頁]({status.source_url})；論文：[研究來源]({status.paper_url})。\n")
        elif status.missing_subsets:
            lines.append(f"\n> {status.dataset_id}：{status.note}。目前只會把核心子集納入實測。\n")
        lines.append(f"\n> 使用註記：{status.license_note}\n")
    required = [status for status in statuses if status.required_for_full_e2]
    if all(status.available for status in required):
        lines += ["", "## 結論", "", "LFW、OODFace、CPLFW、RMFRD 均已就緒，可以進行完整 E2。"]
    else:
        missing = [status.dataset_id for status in required if not status.available]
        lines += ["", "## 結論", "", f"目前仍不能宣稱完整 E2；缺少：{', '.join(missing)}。先完成資料取得，再執行真實模型評估。"]
    md_path = output / "e2_dataset_inventory_中文.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, md_path
