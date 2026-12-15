"""Проверка результатов без PyTorch, датасета, распаковки и загрузки pickle."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

WORK = Path(__file__).resolve().parents[1]
FILES = ["manifests/manifest.csv", "manifests/manifest.json", "configs/m0.json",
         "reports/M0_DATA_CARD.md", "results/environment.json",
         "results/requirements-resolved.txt", "results/baseline/predictions.csv",
         "results/baseline/summary.json", "results/m0/table.csv",
         "results/m0/checks.json", "results/m0/train_grid.png",
         "results/m0/confusion.png"]


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def verify(read):
    def rows(path):
        return list(csv.DictReader(io.StringIO(read(path).decode("utf8"))))

    manifest = rows("manifests/manifest.csv")
    sha = hashlib.sha256(read("manifests/manifest.csv")).hexdigest()
    meta = json.loads(read("manifests/manifest.json"))
    stats = json.loads(read("results/baseline/summary.json"))
    checks = json.loads(read("results/m0/checks.json"))
    require(sha == meta["manifest_sha256"] == stats["manifest_sha256"]
            == checks["manifest_sha256"], "Manifest SHA-256")
    require(json.loads(read("configs/m0.json")) == meta["config"], "Stale configuration")
    require(len(manifest) == meta["n"] == len({r["image_id"] for r in manifest})
            == len({r["image_sha256"] for r in manifest}), "Duplicate image or size")
    seen, truth, train = {}, {}, [0]*4
    for r in manifest:
        split, c = r["split"], int(r["class_id"])
        require(split in ("train", "validation", "test") and c in range(4), "Invalid row")
        require(seen.setdefault(r["source_id"], split) == split, "Source leakage")
        if split == "validation":
            truth[r["image_id"]] = (c, r["source_id"])
        if split == "train":
            train[c] += 1
    pred = rows("results/baseline/predictions.csv")
    require(len(pred) == len(truth) == stats["n_eval"] and stats["split"] == "validation"
            and stats["n_train"] == sum(train), "Wrong evaluation size")
    matrix = [[0]*4 for _ in range(4)]
    for r in pred:
        c, src = truth.pop(r["image_id"])
        p = int(r["y_pred"])
        require(r["split"] == "validation" and src == r["source_id"]
                and c == int(r["y_true"]) == int(r["class_id"]) and p in range(4)
                and int(r["correct"]) == int(c == p), "Inconsistent prediction")
        matrix[c][p] += 1
    require(matrix == stats["confusion_matrix"] and all(map(sum, matrix)), "Wrong matrix")
    score = sum(row[i]/sum(row) for i, row in enumerate(matrix))/4
    table = rows("results/m0/table.csv")
    require(len(table) == 2 and all(r["split"] == "validation" and int(r["n"]) == len(pred)
                                     for r in table), "Wrong table")
    for i, (name, key, value) in enumerate([
            ("constant", "constant_balanced_accuracy", .25),
            ("pixels16-logreg", "balanced_accuracy", score)]):
        require(table[i]["method"] == name and math.isclose(value, stats[key])
                and math.isclose(value, float(table[i]["balanced_accuracy"])), "Wrong metric")
    return {"manifest_sha256": sha, "n_validation": len(pred), "constant": .25,
            "balanced_accuracy": score, "confusion_matrix": matrix}


def pack(work=WORK):
    files = {p: (work/p).read_bytes() for p in FILES}
    verify(files.__getitem__)
    path = work / "M0_review.zip"
    with ZipFile(path, "w", ZIP_DEFLATED) as z:
        for p, data in files.items():
            z.writestr(p, data)
        z.writestr("SHA256.json", json.dumps(
            {p: hashlib.sha256(b).hexdigest() for p, b in files.items()}, indent=2))
    return path


def review(path):
    with ZipFile(path) as z:
        require(sorted(z.namelist()) == sorted(FILES + ["SHA256.json"]), "Unexpected contents")
        hashes = json.loads(z.read("SHA256.json"))
        for name in FILES:
            require(hashlib.sha256(z.read(name)).hexdigest() == hashes[name], name)
        return verify(z.read)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path, nargs="?", default=WORK/"M0_review.zip")
    print(json.dumps(review(parser.parse_args().archive), indent=2))
