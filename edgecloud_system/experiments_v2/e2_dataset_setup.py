"""Inspect and document the E2 dataset stack without fabricating results."""

from __future__ import annotations

import argparse
from pathlib import Path

from edgecloud.e2_datasets import write_inventory


ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect the E2 face dataset catalog")
    parser.add_argument("--catalog", default=str(ROOT / "configs" / "e2_datasets.json"))
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--output", default=str(ROOT / "experiments_v2" / "results" / "e2_dataset_inventory"))
    args = parser.parse_args()
    json_path, report_path = write_inventory(args.catalog, args.output, args.data_root)
    print(f"E2_DATASET_INVENTORY={json_path}")
    print(f"E2_DATASET_REPORT={report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
