import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader
from starter.make_manifest import build_manifest, digest, write_manifest
from work.src.data import PetDataset, remap, read_rows
from work.scripts.review import verify

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"starter"))
from smoke import synthetic_pet


class DataTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)/"pets"
        synthetic_pet(self.root)
        self.path = self.root/"manifest.csv"
        self.rows = build_manifest(self.root, counts=(5, 3, 4))
        write_manifest(self.rows, self.path, {})
        self.ds = PetDataset(self.root, self.path)

    def test_item(self):
        x, c, m, name = self.ds[0]
        self.assertEqual(len(self.ds), 20)
        self.assertEqual((x.dtype, tuple(x.shape)), (torch.float32, (3, 64, 64)))
        self.assertTrue(0 <= x.min() <= x.max() <= 1)
        self.assertEqual(c, 0)
        self.assertEqual(self.rows[0]["image_id"], name)
        self.assertEqual((m.dtype, tuple(m.shape)), (torch.int64, (64, 64)))
        self.assertEqual(set(m.unique().tolist()), {0, 1, 255})

    def test_batch_and_last(self):
        batches = list(DataLoader(self.ds, batch_size=8))
        self.assertEqual([len(b[3]) for b in batches], [8, 8, 4])
        x, c, m, ids = batches[0]
        self.assertEqual(tuple(x.shape), (8, 3, 64, 64))
        self.assertEqual(tuple(m.shape), (8, 64, 64))
        self.assertEqual(c.tolist(), [0]*5+[1]*3)
        self.assertEqual(len(set(ids)), 8)

    def test_mask_mapping(self):
        np.testing.assert_array_equal(remap(np.array([[3, 1, 2]])), [[255, 1, 0]])

    def test_unknown_mask(self):
        with self.assertRaises(ValueError):
            remap(np.array([[4]]))

    def test_registration_and_nearest(self):
        row = self.rows[0]
        a = np.zeros((10, 20), dtype="uint8")
        a[:, :10] = 255
        for key, pixels in [("image", a), ("mask", np.where(a, 1, 2).astype("uint8"))]:
            path = self.root/row[key+"_path"]
            Image.fromarray(pixels).save(path)
            row[key+"_sha256"] = digest(path)
        write_manifest(self.rows, self.path, {})
        x, _, mask, _ = PetDataset(self.root, self.path)[0]
        self.assertTrue(torch.equal(x[0] > .5, mask.bool()))
        self.assertEqual(mask.sum().item(), 64*32)

    def test_swap_same_id(self):
        for key in ("image_path", "mask_path"):
            p = self.root/self.rows[0][key]
            old = p.read_bytes()
            p.write_bytes(old + b"corrupted")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                self.ds[0]
            p.write_bytes(old)

    def test_manifest_tamper(self):
        self.path.write_bytes(self.path.read_bytes()+b"\n")
        with self.assertRaisesRegex(ValueError, "Manifest hash"):
            read_rows(self.path)

    def test_source_leak(self):
        self.rows[5]["source_id"] = self.rows[0]["source_id"]
        with self.assertRaisesRegex(ValueError, "leakage"):
            write_manifest(self.rows, self.path, {})

    def test_valid_group(self):
        self.rows[1]["source_id"] = self.rows[0]["source_id"]
        write_manifest(self.rows, self.path, {})
        self.assertEqual(len(read_rows(self.path)), 48)

    def test_validation_only(self):
        self.assertEqual(len(PetDataset(self.root, self.path, "validation")), 12)
        with self.assertRaises(ValueError):
            PetDataset(self.root, self.path, "test")

    def test_rebuild_lf(self):
        other = self.root/"other.csv"
        write_manifest(build_manifest(self.root, counts=(5, 3, 4)), other, {})
        self.assertEqual(digest(other), digest(self.path))
        self.assertNotIn(b"\r", self.path.read_bytes())

    def test_review_rejects_wrong_metric(self):
        from baseline import run
        out = self.root/"baseline"
        write_manifest(self.rows, self.path, {"config": {}})
        run(self.root, self.path, out, split="validation")
        stats = json.loads((out/"summary.json").read_text())
        files = {
            "configs/m0.json": b"{}",
            "manifests/manifest.csv": self.path.read_bytes(),
            "manifests/manifest.json": self.path.with_suffix(".json").read_bytes(),
            "results/m0/checks.json": json.dumps({"manifest_sha256": digest(self.path)}).encode(),
            "results/baseline/predictions.csv": (out/"predictions.csv").read_bytes(),
            "results/baseline/summary.json": (out/"summary.json").read_bytes(),
            "results/m0/table.csv": (
                "method,split,n,balanced_accuracy\nconstant,validation,12,0.25\n"
                f"pixels16-logreg,validation,12,{stats['balanced_accuracy']}\n"
            ).encode(),
        }
        verify(files.__getitem__)
        key = "results/baseline/summary.json"
        d = json.loads(files[key])
        d["balanced_accuracy"] = -1
        files[key] = json.dumps(d).encode()
        with self.assertRaisesRegex(ValueError, "Wrong metric"):
            verify(files.__getitem__)
