"""M2. Прогноз, эксперимент, проверка и обмен результатами."""
import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED
from work.scripts.review import WORK,verify as verify_m0
from work.src.m2_metrics import summarize, METHODS
from hashlib import sha256

OUT=WORK/"results/m2"
CFG=WORK/"configs/m2.json"
MAN=WORK/"manifests/manifest.csv"
BEFORE=WORK/"reports/M2_BEFORE.md"
CARD=WORK/"reports/M2_EXPERIMENT_CARD.md"
TEMPLATE=WORK/"reports/M2_TEMPLATE.md"
FILES="predictions.csv grid.csv atlas.csv features.csv library.csv controls.csv edges.png examples.png geometry.png accuracy.png".split()
EXTRA="manifests/manifest.csv manifests/manifest.json configs/m2.json reports/M2_BEFORE.md reports/M2_EXPERIMENT_CARD.md results/m2/summary.json".split()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def config():
    c=read(CFG)
    if c["C"]!=[.1,1,10] or not 0<c["eps"]<1 or c["max_iter"]<1:
        raise ValueError("M2 configuration")
    return c


def plan():
    if BEFORE.exists() or (OUT/"summary.json").exists():
        raise FileExistsError("M2 plan already exists. Preserve it and run or verify.")
    if not MAN.exists():
        raise FileNotFoundError("Run M0 first: python -m work.scripts.m0 run")
    verify_m0(lambda p:(WORK/p).read_bytes())
    original=WORK.parent/"course/templates/EXPERIMENT_CARD.md"
    lines=TEMPLATE.read_text(encoding="utf8").splitlines()
    if original.exists() and lines!=original.read_text(encoding="utf8").splitlines():
        raise ValueError("Course template changed")
    lines=lines[:lines.index("**После запуска**")]
    lines[2]+=" M2, Андреев С. В. и Лебедев А. Д., "+stamp()
    cfg=config()
    answers=[
        "Локальные нормированные градиенты могут сохранить информацию о породе при изменении яркости на Pet compact.",
        "Гипотеза M2 с помощью ИИ. Мотивация — Dalal и Triggs (2005), §§6.2–6.4. Статья посвящена детекции людей.",
        "Представление — RGB 16×16 или HOG-lite на grayscale 64×64.",
        "Средняя balanced accuracy двух множителей яркости на validation. Единица расчёта — исходное фото. Сравнение HOG-lite минус pixels16. Отдельно оцениваем изменение от clean.",
        "Одинаковые ID и искажения, StandardScaler и логистическая регрессия обучаются на train. C выбирается отдельно по чистой validation, при равенстве берём меньший C. Примеры — первый ID каждого типа в порядке clean, яркость, поворот, размытие, сдвиг, шум, затем по уровню и ID.",
        cfg["forecast"],cfg["revision"],
        f"2 метода × 3 значения C, предел {cfg['max_iter']} итераций на обучение. Без подбора по искажениям. Manifest {sha(MAN)}, конфиг {sha(CFG)}."
    ]
    for i,a in zip([i for i,l in enumerate(lines) if l.startswith("- ")], answers,strict=True):
        lines[i]+=" "+a
    BEFORE.write_text("\n".join(lines)+"\n",encoding="utf8",newline="\n")
    print(BEFORE)


def describe(e):
    if e is None:
        return "Пример данного типа на всех проверенных условиях не найден."
    labels=("Abyssinian","Bengal","beagle","pug")
    return (f"{e['image_id']} ({e['transform']}, {e['level']}). Истина {labels[e['true']]}, "
            f"pixels16 → {labels[e['pixels']]}, HOG-lite → {labels[e['hog']]}.")


def complete(info):
    s=info["scores"]
    lines=TEMPLATE.read_text(encoding="utf8").splitlines()
    lines=lines[lines.index("**После запуска**"):]
    answers=[
        f"work/configs/m2.json, seed {info['config']['seed']}, manifest {info['manifest']}. Старт {info['started']}, вычисления {info['seconds']:.3f} с.",
        f"Средняя BA при изменении яркости — pixels16 {s['brightness'][0]:.2%}, HOG-lite {s['brightness'][1]:.2%}. Разность {s['difference_pp']:+.2f} п.п. Одна validation служит также для выбора C. Малый объём и связанные кадры ограничивают вывод.",
        describe(s["examples"]["loss"])+" "+describe(s["examples"]["win"]),
        "Градиенты могут сохранять текстуру шерсти, но теряют цвет. Разница может также зависеть от разрешения 64×64 против 16×16.",
        "Сравнить RGB и grayscale при одинаковой стороне, затем grayscale и HOG-lite при 64×64 с той же сеткой C.",
        "Плановая сетка выполнена полностью. Диагностика фона и признаков показана отдельно."
    ]
    for i,a in zip([i for i,l in enumerate(lines) if l.startswith("- ")],answers,strict=True):
        lines[i]+=" "+a
    CARD.write_text(BEFORE.read_text(encoding="utf8")+"\n".join(lines)+"\n",encoding="utf8",newline="\n")


def verify(work=WORK):
    out=work/"results/m2"
    info=read(out/"summary.json")
    man=work/"manifests/manifest.csv"
    before=work/"reports/M2_BEFORE.md"
    if (set(info["files"])!=set(FILES) or sha(man)!=info["manifest"]
            or read(man.with_suffix(".json"))["manifest_sha256"]!=sha(man)
            or read(work/"configs/m2.json")!=info["config"]
            or sha(work/"configs/m2.json") not in before.read_text(encoding="utf8")
            or sha(before)!=info["before"] or sha(work/"reports/M2_EXPERIMENT_CARD.md")!=info["card"]):
        raise ValueError("M2 provenance mismatch")
    for f in FILES:
        if sha(out/f)!=info["files"][f]:
            raise ValueError(f"Wrong SHA-256: {f}")
    pred=rows(out/"predictions.csv")
    if summarize(pred,rows(man))!=info["scores"]:
        raise ValueError("Metric mismatch")
    for m in METHODS:
        grid=[r for r in rows(out/"grid.csv") if r["method"]==m]
        if sorted(float(r["C"]) for r in grid)!=[.1,1.,10.] or any(r["split"]!="validation" or r["transform"]!="clean" for r in grid):
            raise ValueError("Invalid grid")
        best=max(grid,key=lambda r:(float(r["ba"]),-float(r["C"])))
        if float(best["C"])!=info["models"][m]["C"] or abs(float(best["ba"])-next(
                r["ba"] for r in info["scores"]["rows"] if r["method"]==m and r["transform"]=="clean"))>1e-10:
            raise ValueError("Grid selection mismatch")
        model=work/"checkpoints/m2"/(m+".pkl")
        if model.exists() and sha(model)!=info["models"][m]["sha256"]:
            raise ValueError("Model mismatch")
    print("M2 OK:",len(pred),"validation predictions")
    return info


def review(path):
    expected=EXTRA+["results/m2/"+f for f in FILES]
    with ZipFile(path) as z, tempfile.TemporaryDirectory() as tmp:
        if sorted(z.namelist())!=sorted(expected):
            raise ValueError("Unexpected archive contents")
        for key in expected:
            p=Path(tmp)/key
            p.parent.mkdir(parents=True,exist_ok=True)
            p.write_bytes(z.read(key))
        return verify(Path(tmp))


def run():
    if not BEFORE.exists():
        raise RuntimeError("Run python -m work.scripts.m2 plan")
    if (OUT/"summary.json").exists():
        raise FileExistsError("M2 complete. Use verify.")
    text=BEFORE.read_text(encoding="utf8")
    if sha(CFG) not in text or sha(MAN) not in text:
        raise ValueError("Inputs differ from forecast")
    verify_m0(lambda p:(WORK/p).read_bytes())
    from work.src.m2_experiment import experiment
    OUT.mkdir(parents=True,exist_ok=True)
    info=experiment(WORK,config(),stamp())
    info.update(manifest=sha(MAN),before=sha(BEFORE),files={f:sha(OUT/f) for f in FILES})
    complete(info)
    info["card"]=sha(CARD)
    (OUT/"summary.json").write_text(json.dumps(info,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf8",newline="\n")
    verify()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("step",choices=["plan","run","verify","reference","pack","review"])
    p.add_argument("--archive",type=Path,default=WORK/"M2_review.zip")
    args=p.parse_args()
    if args.step=="plan":
        plan()
    elif args.step=="run":
        run()
    elif args.step=="verify":
        verify()
    elif args.step=="reference":
        verify(WORK.parent/"reference/m2")
    elif args.step=="review":
        review(args.archive)
    else:
        verify()
        with ZipFile(WORK/"M2_review.zip","w",ZIP_DEFLATED) as z:
            for key in EXTRA+["results/m2/"+f for f in FILES]:
                z.write(WORK/key,key)
        review(WORK/"M2_review.zip")
