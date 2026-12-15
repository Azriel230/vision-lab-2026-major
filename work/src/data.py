"""M0. Детерминированная загрузка Pet по manifest, без аугментации."""
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from starter.make_manifest import CLASSES, digest, validate_manifest


def read_rows(path):
    path = Path(path)
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
    if digest(path) != meta["manifest_sha256"]:
        raise ValueError("Manifest hash mismatch")
    with path.open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    validate_manifest(rows)
    if len(rows) != meta["n"]:
        raise ValueError("Incorrect row count")
    for row in rows:
        c = int(row["class_id"])
        if c not in range(4) or CLASSES[c] != row["class_name"]:
            raise ValueError("Wrong class mapping")
        name = row["image_id"]
        if (name.rsplit("_", 1)[0] != CLASSES[c] or
                row["image_path"] != f"images/{name}.jpg" or
                row["mask_path"] != f"annotations/trimaps/{name}.png"):
            raise ValueError(f"Image path or breed mismatch: {name}")
    return rows


def remap(mask):
    if mask.ndim != 2 or not np.isin(mask, [1, 2, 3]).all():
        raise ValueError("Unexpected trimap values")
    return np.array([0, 1, 0, 255], dtype=np.int64)[mask]


class PetDataset(Dataset):
    def __init__(self, root, manifest, split="train"):
        if split not in ("train", "validation"):
            raise ValueError("M0 supports train and validation only")
        self.root = Path(root)
        self.rows = [r for r in read_rows(manifest) if r["split"] == split]
        if not self.rows:
            raise ValueError("Empty split")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image_id = row["image_id"]
        for key in ("image", "mask"):
            path = self.root / row[key + "_path"]
            if digest(path) != row[key + "_sha256"]:
                raise ValueError(f"{key} hash mismatch: {image_id}")
        with Image.open(self.root / row["image_path"]) as photo, \
                Image.open(self.root / row["mask_path"]) as mask:
            if photo.size != mask.size:
                raise ValueError(f"Image/mask size mismatch: {image_id}")
            # Палитровые PNG хранят исходные индексы. convert('L') их изменит.
            labels = remap(np.asarray(mask))
            photo = photo.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)
            target = Image.fromarray(labels.astype("uint8")).resize(
                (64, 64), Image.Resampling.NEAREST)
            x = torch.from_numpy(np.array(photo)).permute(2, 0, 1).contiguous().float() / 255
            y = torch.from_numpy(np.array(target, dtype=np.int64))
        return x, int(row["class_id"]), y, image_id
