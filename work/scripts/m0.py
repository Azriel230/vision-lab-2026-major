"""Запуск из корня проекта через python -m work.scripts.m0 <этап>."""
import argparse
import csv
import json

import subprocess
import sys
import tempfile
from work.scripts.data_card import write_card
from datetime import datetime, timezone
from pathlib import Path

from work.scripts.review import WORK, pack

ROOT = WORK.parent
DATA = WORK/"data/oxford-iiit-pet"
MAN = WORK/"manifests/manifest.csv"
OUT = WORK/"results/m0"
CONFIG = WORK/"configs/m0.json"


def call(*args):
    subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, check=True)


def check():
    call("-m", "unittest", "discover", "-s", "starter/tests", "-v")
    call("-m", "unittest", "discover", "-s", "work/tests", "-v")
    call("starter/smoke.py", "--out", WORK/"results/smoke")
    call("starter/env_check.py", "--check-imports", "--out", WORK/"results/environment.json")
    frozen = subprocess.check_output([sys.executable, "-m", "pip", "freeze"])
    (WORK/"results/requirements-resolved.txt").write_bytes(frozen)


def prepare():
    from torchvision.datasets import OxfordIIITPet
    OxfordIIITPet(str(DATA.parent), split="trainval",
                  target_types=("category", "segmentation"), download=True)


def audit(root, rows, out):
    """dHash рассматривает только структуру миниатюры, порог не решает судьбу пары."""
    import numpy as np
    from PIL import Image, ImageDraw
    hashes = []
    for row in rows:
        with Image.open(root/row["image_path"]) as im:
            a = np.asarray(im.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
        hashes.append(int.from_bytes(np.packbits(a[:, 1:] > a[:, :-1]).tobytes(), "big"))
    pairs = sorted(((h ^ hashes[j]).bit_count(), i, j)
                   for i, h in enumerate(hashes) for j in range(i))
    sample = pairs[:max(12, sum(d <= 6 for d, _, _ in pairs))]
    with (out/"near.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["distance", "id_a", "id_b", "split_a", "split_b"])
        for d, i, j in sample:
            w.writerow([d, rows[i]["image_id"], rows[j]["image_id"],
                        rows[i]["split"], rows[j]["split"]])
    panel = Image.new("RGB", (900, 4*120), "white")
    draw = ImageDraw.Draw(panel)
    for k, (d, i, j) in enumerate(sample[:12]):
        x, y = (k%3)*300, (k//3)*120
        for offset, idx in enumerate((i, j)):
            left = x+offset*145
            with Image.open(root/rows[idx]["image_path"]) as im:
                im.thumbnail((140, 94))
                panel.paste(im.convert("RGB"), (left, y))
            draw.text((left, y+94), rows[idx]["image_id"], fill="black")
        draw.text((x+275, y), str(d), fill="black")
    panel.save(out/"near.png")


def manifest():
    from starter.make_manifest import build_manifest, write_manifest, CLASSES
    from work.src.data import read_rows
    cfg = json.loads(CONFIG.read_text(encoding="utf8"))
    if (cfg["mode"], cfg["seed"]) != ("compact", 2026):
        raise ValueError("M0 protocol: compact, seed 2026")
    if cfg["excluded"] and not cfg["exclusion_reason"].strip():
        raise ValueError("Document exclusion_reason")
    def build():
        rows = build_manifest(DATA, cfg["mode"], cfg["seed"], cfg["excluded"])
        groups = cfg["source_groups"]
        if set(groups) - {r["image_id"] for r in rows}:
            raise ValueError("Unknown image in source_groups")
        for row in rows:
            row["source_id"] = groups.get(row["image_id"], row["image_id"])
        return rows
    meta = dict(config=cfg, mode=cfg["mode"], seed=cfg["seed"], classes=CLASSES,
                excluded=cfg["excluded"])
    rows = build()
    with tempfile.TemporaryDirectory() as tmp:
        ref = write_manifest(build(), Path(tmp)/"repeat.csv", meta)
        saved = write_manifest(rows, MAN, meta)
        if saved != ref:
            raise ValueError("Non-deterministic manifest")
    read_rows(MAN)
    OUT.mkdir(parents=True, exist_ok=True)
    audit(DATA, rows, OUT)
    print("SHA-256:", saved["manifest_sha256"], "Audit:", OUT/"near.png")
    return rows, saved


def inspect_batches(root, path, size, out):
    import torch
    from torch.utils.data import DataLoader
    from work.src.data import PetDataset
    from starter.make_manifest import CLASSES
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    check_info = {}
    for split in ("train", "validation"):
        ds = PetDataset(root, path, split)
        count = 0
        for x, y, m, ids in DataLoader(ds, batch_size=size, shuffle=False, num_workers=0):
            n = len(ids)
            if (x.shape != (n, 3, 64, 64) or x.dtype != torch.float32
                    or not ((x >= 0) & (x <= 1)).all()
                    or y.shape != (n,) or y.dtype != torch.long or not ((0 <= y) & (y < 4)).all()
                    or m.shape != (n, 64, 64) or m.dtype != torch.long
                    or not set(m.unique().tolist()) <= {0, 1, 255}):
                raise ValueError(f"Batch contract failed: {ids}")
            if count == 0:
                check_info[split] = dict(image=list(x.shape), label=list(y.shape),
                                         mask=list(m.shape), ids=list(ids))
            count += n
        check_info[split]["checked"] = count
        if split == "train":
            fig, axes = plt.subplots(3, 4, figsize=(10, 8), constrained_layout=True)
            for c in range(4):
                chosen = sorted((r["image_id"], i) for i, r in enumerate(ds.rows)
                                if int(r["class_id"]) == c)[:3]
                for ax, (_, i) in zip(axes[:, c], chosen):
                    img, _, mask, name = ds[i]
                    ax.imshow(img.permute(1, 2, 0))
                    ax.contour((mask == 1).numpy(), levels=[.5], colors=["cyan"], linewidths=1)
                    ax.set_title(name)
                    ax.axis("off")
            fig.suptitle("Train | RGB 64x64 | cyan = foreground contour")
            fig.savefig(out/"train_grid.png", dpi=125)
            plt.close(fig)
    return check_info


def plot_matrix(stats):
    import matplotlib.pyplot as plt
    from starter.make_manifest import CLASSES
    fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
    ax.imshow(stats["confusion_matrix"], cmap="Blues", vmin=0,
              vmax=max(map(max, stats["confusion_matrix"]))*1.7)
    for i, row in enumerate(stats["confusion_matrix"]):
        for j, a in enumerate(row):
            ax.text(j, i, str(a), ha="center", va="center")
    ax.set(xticks=range(4), yticks=range(4), xticklabels=CLASSES, yticklabels=CLASSES,
           ylabel="True", xlabel="Predicted", title=f"Pixels16 | validation | n={stats['n_eval']}")
    fig.savefig(OUT/"confusion.png", dpi=125)
    plt.close(fig)


def run():
    check()
    prepare()
    rows, meta = manifest()
    cfg = meta["config"]
    sha = meta["manifest_sha256"]
    report = inspect_batches(DATA, MAN, cfg["batch_size"], OUT)
    report.update(manifest_sha256=sha, repeat_equal=True,
                  utc=datetime.now(timezone.utc).isoformat())
    (OUT/"checks.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    base = WORK/"results/baseline"
    call("starter/baseline.py", "--data-root", DATA, "--manifest", MAN,
         "--out", base, "--split", "validation")
    stats = json.loads((base/"summary.json").read_text(encoding="utf8"))
    with (OUT/"table.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["method", "split", "n", "balanced_accuracy"])
        for method, key in [("constant", "constant_balanced_accuracy"),
                            ("pixels16-logreg", "balanced_accuracy")]:
            w.writerow([method, "validation", stats["n_eval"], stats[key]])
    plot_matrix(stats)
    write_card()
    print("Ready:", pack())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["check", "audit", "run", "card", "pack"])
    step = parser.parse_args().step
    if step == "audit":
        prepare()
        before = OUT/"original"
        before.mkdir(parents=True, exist_ok=True)
        from starter.make_manifest import build_manifest
        audit(DATA, build_manifest(DATA, "compact", 2026), before)
        manifest()
    elif step == "check":
        check()
    elif step == "run":
        run()
    elif step == "card":
        print(write_card())
        print(pack())
    else:
        print(pack())
