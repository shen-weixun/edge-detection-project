import json
import tempfile
import unittest
from pathlib import Path

from edgecloud.e2_datasets import (
    FaceImageRecord,
    build_cross_dataset_pairs,
    build_verification_pairs,
    inspect_catalog,
    load_explicit_pairs,
    write_inventory,
)


class E2DatasetTests(unittest.TestCase):
    def _catalog(self, root: Path) -> Path:
        path = root / "catalog.json"
        path.write_text(json.dumps({
            "data_root": "data",
            "datasets": [
                {
                    "id": "toy",
                    "name_zh": "測試資料",
                    "role": "primary",
                    "scenario": "測試",
                    "loader": "directory_pairs",
                    "relative_root": "toy",
                    "expected_extensions": [".jpg"],
                    "expected_subsets": ["normal"],
                    "source_url": "https://example.com/data",
                    "paper_url": "https://example.com/paper",
                    "license_note": "test",
                    "required_for_full_e2": True,
                }
            ],
        }, ensure_ascii=False), encoding="utf-8")
        return path

    def test_inventory_reports_missing_subset_without_marking_ready(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "data" / "toy" / "normal" / "alice").mkdir(parents=True)
            (root / "data" / "toy" / "normal" / "alice" / "a.jpg").write_bytes(b"x")
            statuses = inspect_catalog(self._catalog(root), root / "data")
            self.assertEqual(len(statuses), 1)
            self.assertTrue(statuses[0].available)
            self.assertEqual(statuses[0].file_count, 1)

    def test_pair_builder_keeps_subset_and_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "data"
            for identity in ("alice", "bob"):
                identity_dir = dataset / "normal" / identity
                identity_dir.mkdir(parents=True)
                for index in (1, 2):
                    (identity_dir / f"{identity}_{index}.jpg").write_bytes(b"x")
            from edgecloud.e2_datasets import load_directory_records
            records = load_directory_records("toy", dataset, [".jpg"])
            pairs = build_verification_pairs(records, max_genuine_per_subset=10, max_impostor_per_subset=10)
            self.assertEqual({pair.subset for pair in pairs}, {"normal"})
            self.assertEqual({pair.label for pair in pairs}, {"genuine", "impostor"})

    def test_cross_pair_builder_uses_clean_reference_and_condition_query(self):
        references = [FaceImageRecord("lfw", "clean", "alice", "clean/alice.jpg"), FaceImageRecord("lfw", "clean", "bob", "clean/bob.jpg")]
        queries = [FaceImageRecord("oodface", "LFW-C", "alice", "ood/alice.jpg"), FaceImageRecord("oodface", "LFW-C", "bob", "ood/bob.jpg")]
        pairs = build_cross_dataset_pairs(references, queries, max_genuine=2, max_impostor=2)
        self.assertEqual({pair.dataset_id for pair in pairs}, {"oodface"})
        self.assertTrue(all(pair.left.startswith("clean/") for pair in pairs))
        self.assertTrue(all(pair.right.startswith("ood/") for pair in pairs))
        self.assertEqual({pair.label for pair in pairs}, {"genuine", "impostor"})

    def test_write_inventory_outputs_json_and_markdown(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "out"
            json_path, md_path = write_inventory(self._catalog(root), output, root / "data")
            self.assertTrue(json_path.exists())
            self.assertTrue(md_path.exists())
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertFalse(payload["full_e2_ready"])

    def test_explicit_pair_loader_respects_label_cap_and_fold(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pair_file = root / "pairs.csv"
            pair_file.write_text(
                "pair_id,fold_id,is_same,image_a,image_b,image_a_path,image_b_path\n"
                "0,1,1,A_1.jpg,A_2.jpg,a.jpg,b.jpg\n"
                "1,1,0,A_1.jpg,B_1.jpg,c.jpg,d.jpg\n"
                "2,2,1,A_2.jpg,A_3.jpg,e.jpg,f.jpg\n",
                encoding="utf-8",
            )
            pairs = load_explicit_pairs("toy", root, "pairs.csv", max_pairs_per_label=1, folds={1})
            self.assertEqual(len(pairs), 2)
            self.assertEqual({pair.label for pair in pairs}, {"genuine", "impostor"})


if __name__ == "__main__":
    unittest.main()
