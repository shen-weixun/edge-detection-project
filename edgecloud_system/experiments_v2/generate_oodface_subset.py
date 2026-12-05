"""Generate a reproducible OODFace-style LFW-C corruption subset.

The upstream OODFace repository provides the corruption protocol and names but
does not ship a large image archive.  This script creates a small, auditable
LFW-C subset from the already downloaded LFW images.  It is intentionally
limited to common corruptions; it must not be described as the complete
30-scenario OODFace benchmark.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from edgecloud.face_auth import _load_lfw, _to_bgr


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CORRUPTIONS = (
    "brightness",
    "gaussian_noise",
    "motion_blur",
    "jpeg_compression",
    "pixelate",
    "random_occlusion",
)


def _stable_seed(seed: int, identity: str, image_index: int, corruption: str, severity: int) -> int:
    payload = f"{seed}|{identity}|{image_index}|{corruption}|{severity}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:4], "little")


def _motion_blur(image: np.ndarray, severity: int) -> np.ndarray:
    size = 2 * int(severity) + 1
    kernel = np.zeros((size, size), dtype=np.float32)
    kernel[size // 2, :] = 1.0 / size
    return cv2.filter2D(image, -1, kernel)


def _pixelate(image: np.ndarray, severity: int) -> np.ndarray:
    height, width = image.shape[:2]
    scale = max(2, 2 + int(severity) * 2)
    small = cv2.resize(image, (max(1, width // scale), max(1, height // scale)), interpolation=cv2.INTER_AREA)
    # LFW images are already small (typically 125x94).  Nearest-neighbour
    # reconstruction makes severity 2+ become hard blocks that SCRFD cannot
    # detect at all, producing no evaluable verification pairs.  Linear
    # reconstruction preserves the monotonic pixelation while keeping the
    # degraded-face benchmark measurable; detection failures remain observable
    # through the embedding-success rate.
    return cv2.resize(small, (width, height), interpolation=cv2.INTER_LINEAR)


def _corrupt(image: np.ndarray, corruption: str, severity: int, rng: np.random.Generator) -> np.ndarray:
    output = image.copy()
    if corruption == "brightness":
        beta = -12.0 * severity
        return np.clip(output.astype(np.float32) + beta, 0, 255).astype(np.uint8)
    if corruption == "gaussian_noise":
        sigma = 7.0 * severity
        noise = rng.normal(0.0, sigma, size=output.shape)
        return np.clip(output.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if corruption == "motion_blur":
        return _motion_blur(output, severity)
    if corruption == "jpeg_compression":
        quality = max(5, 85 - 16 * severity)
        ok, encoded = cv2.imencode(".jpg", output, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not ok:
            raise RuntimeError("Unable to encode generated JPEG corruption")
        decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if decoded is None:
            raise RuntimeError("Unable to decode generated JPEG corruption")
        return decoded
    if corruption == "pixelate":
        return _pixelate(output, severity)
    if corruption == "random_occlusion":
        height, width = output.shape[:2]
        fraction = min(0.60, 0.10 + severity * 0.10)
        block_width = max(1, int(width * fraction))
        block_height = max(1, int(height * fraction))
        x = int(rng.integers(0, max(1, width - block_width + 1)))
        y = int(rng.integers(0, max(1, height - block_height + 1)))
        output[y:y + block_height, x:x + block_width] = 0
        return output
    raise ValueError(f"Unsupported corruption: {corruption}")


def generate(
    output_root: str | Path,
    data_home: str | Path,
    seed: int = 20261128,
    max_identities: int = 20,
    max_images_per_identity: int = 6,
    corruptions: tuple[str, ...] = DEFAULT_CORRUPTIONS,
    severities: tuple[int, ...] = (1, 2, 3, 4, 5),
) -> Path:
    people = _load_lfw(data_home, min_faces_per_person=10)
    target_to_indices: dict[int, list[int]] = {}
    for index, target in enumerate(people.target):
        target_to_indices.setdefault(int(target), []).append(index)
    selected_targets = [
        target for target, indices in sorted(target_to_indices.items()) if len(indices) >= 4
    ][:max_identities]
    output = Path(output_root) / "LFW-C"
    output.mkdir(parents=True, exist_ok=True)
    generated = 0
    written = 0
    for target in selected_targets:
        identity = str(people.target_names[target]).replace("/", "_")
        identity_dir = output / identity
        identity_dir.mkdir(parents=True, exist_ok=True)
        for image_index in target_to_indices[target][:max_images_per_identity]:
            image = _to_bgr(people.images[image_index])
            for corruption in corruptions:
                for severity in severities:
                    rng = np.random.default_rng(_stable_seed(seed, identity, image_index, corruption, severity))
                    changed = _corrupt(image, corruption, severity, rng)
                    filename = f"{identity}_{image_index:05d}__{corruption}__s{severity}.jpg"
                    if not cv2.imwrite(str(identity_dir / filename), changed):
                        raise RuntimeError(f"Unable to write generated image: {identity_dir / filename}")
                    generated += 1
                    written += 1
    manifest = {
        "dataset_id": "oodface",
        "subset": "LFW-C",
        "source_dataset": "LFW",
        "reference_repository": "https://github.com/kkkcx/OODFace",
        "paper": "https://arxiv.org/abs/2412.02479",
        "generator": "edgecloud.experiments_v2.generate_oodface_subset",
        "seed": seed,
        "identity_count": len(selected_targets),
        "max_images_per_identity": max_images_per_identity,
        "corruptions": list(corruptions),
        "severities": list(severities),
        "generated_image_count": generated,
        "written_image_count": written,
        "scope_note": "這是以 OODFace corruption 命名與嚴重度概念產生的 LFW-C 核心子集，不是完整 30 情境 OODFace benchmark。pixelate 使用 INTER_LINEAR 重建，以避免小尺寸 LFW crop 在中高嚴重度下全部失去可偵測性。",
        "pixelate_reconstruction": "cv2.INTER_LINEAR",
    }
    manifest_path = output / "oodface_lfw_c_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate the reproducible LFW-C core subset")
    parser.add_argument("--data-home", default=str(ROOT / "artifacts" / "face_data"))
    parser.add_argument("--output-root", default=str(ROOT / "artifacts" / "face_data" / "oodface"))
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--max-identities", type=int, default=20)
    parser.add_argument("--max-images-per-identity", type=int, default=6)
    parser.add_argument("--corruptions", default=','.join(DEFAULT_CORRUPTIONS))
    parser.add_argument("--severities", default="1,2,3,4,5")
    args = parser.parse_args()
    manifest = generate(
        args.output_root,
        args.data_home,
        args.seed,
        args.max_identities,
        args.max_images_per_identity,
        tuple(value.strip() for value in args.corruptions.split(',') if value.strip()),
        tuple(int(value.strip()) for value in args.severities.split(',') if value.strip()),
    )
    print(f"OODFACE_MANIFEST={manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
