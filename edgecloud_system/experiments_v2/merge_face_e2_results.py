"""Merge independently measured E2 dataset results without rerunning inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from face_e2e_validation import write_outputs


def main() -> int:
    parser = argparse.ArgumentParser(description="Merge E2 face-quality JSON outputs")
    parser.add_argument("--base", required=True, help="LFW/OODFace result JSON")
    parser.add_argument("--supplement", required=True, help="Corrected supplement result JSON")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    base = json.loads(Path(args.base).read_text(encoding="utf-8"))
    supplement = json.loads(Path(args.supplement).read_text(encoding="utf-8"))
    merged = dict(base)
    datasets = dict(base.get("datasets", {}))
    datasets.update(supplement.get("datasets", {}))
    merged["datasets"] = datasets

    status_by_id = {item["dataset_id"]: item for item in base.get("dataset_statuses", [])}
    status_by_id.update({item["dataset_id"]: item for item in supplement.get("dataset_statuses", [])})
    merged["dataset_statuses"] = [status_by_id[key] for key in sorted(status_by_id)]
    merged["interpretation"] = (
        base.get("interpretation", "")
        + " CPLFW 使用修正後的官方 explicit pairs 路徑解析結果合併。"
    )
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    write_outputs(merged, output)
    print(f"MERGED_FACE_E2_JSON={output / 'face_e2e_validation.json'}")
    print(f"MERGED_FACE_E2_REPORT={output / 'face_e2e_validation_中文.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
