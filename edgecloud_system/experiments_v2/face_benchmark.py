"""Build real InsightFace/ArcFace profiles from the public LFW dataset."""

from __future__ import annotations

import argparse

from edgecloud.face_auth import build_face_benchmark


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="configs/face_benchmark.json")
    parser.add_argument("--data-home", default="artifacts/face_data")
    parser.add_argument("--max-identities", type=int, default=20)
    parser.add_argument("--max-images-per-identity", type=int, default=6)
    args = parser.parse_args()
    path = build_face_benchmark(
        args.output,
        data_home=args.data_home,
        max_identities=args.max_identities,
        max_images_per_identity=args.max_images_per_identity,
    )
    print(f"FACE_BENCHMARK={path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
