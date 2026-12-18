"""Сдвиг оригинала до уменьшения. Разметка нужна только для отбора."""
from PIL import Image
import numpy as np
import torch

from starter.make_manifest import digest
from work.src.cnn import translate


def load(root, rows, split):
    if split not in ("train", "validation"):
        raise ValueError("Only train and validation in M1")
    samples = []
    for r in rows:
        if r["split"] != split:
            continue
        for key in ("image", "mask"):
            if digest(root/r[key+"_path"]) != r[key+"_sha256"]:
                raise ValueError("File mismatch: " + r["image_id"])
        with Image.open(root/r["image_path"]) as im, Image.open(root/r["mask_path"]) as mask:
            rgb, fg = np.array(im.convert("RGB")), np.asarray(mask) == 1
        if not fg.any() or fg.shape != rgb.shape[:2]:
            raise ValueError("Invalid foreground: " + r["image_id"])
        samples.append((r, rgb, fg))
    return samples


def view(sample, percent):
    r, rgb, fg = sample
    dx = round(rgb.shape[1] * percent / 100)
    moved = translate(rgb, dx, 128) if dx else rgb
    retained = float(translate(fg, dx).sum()/fg.sum()) if dx else 1.
    photo = Image.fromarray(moved)
    x = np.array(photo.resize((64,64), Image.Resampling.BILINEAR))
    return torch.from_numpy(x).permute(2,0,1).float()/255, retained, dx


def inputs(samples, shifts):
    return torch.stack([view(s, dx)[0] for s, dx in zip(samples, shifts, strict=True)])


def schedule(n, cfg):
    rng = np.random.default_rng(cfg["seed"])
    aug = np.random.default_rng(np.random.SeedSequence([cfg["seed"], 1]))
    limit = cfg["max_shift_percent"]
    return [(rng.permutation(n).tolist(), aug.uniform(-limit,limit,size=n).tolist())
            for _ in range(cfg["epochs"])]
