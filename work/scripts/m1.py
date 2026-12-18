"""M1: plan → run → verify. Входные данные берутся из завершённого M0."""
import argparse
import csv
import hashlib
import json
import platform
import tempfile
from pathlib import Path
import time
from datetime import datetime, timezone

from zipfile import ZipFile, ZIP_DEFLATED

from work.scripts.review import WORK, verify as verify_m0

OUT = WORK/"results/m1"
CK = WORK/"checkpoints/m1"
MAN = WORK/"manifests/manifest.csv"
CFG = WORK/"configs/m1.json"
BEFORE = WORK/"reports/M1_BEFORE.md"
CARD = WORK/"reports/M1_EXPERIMENT_CARD.md"
METHODS = ["cnn-plain", "cnn-shift"]


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n",
                    encoding="utf8", newline="\n")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(path, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def config():
    c = read(CFG)
    if not (1 <= c["epochs"] <= 10 and c["batch_size"] > 0 and c["lr"] > 0
            and c["eval_percent"] == [0,5,10] and c["max_loss_fraction"] == .1
            and 0 < c["max_shift_percent"] <= 10 and c["debug_steps"] >= 20):
        raise ValueError("Check M1 parameters")
    return c


def plan():
    if not MAN.exists():
        raise FileNotFoundError("Run python -m work.scripts.m0 run before M1")
    verify_m0(lambda p: (WORK/p).read_bytes())
    if BEFORE.exists() or (OUT/"summary.json").exists():
        raise FileExistsError("Plan exists. Preserve the previous run before creating a new plan.")
    c = config()
    template = WORK/"reports/M1_TEMPLATE.md"
    original = WORK.parent/"course/templates/EXPERIMENT_CARD.md"
    lines = template.read_text(encoding="utf8").splitlines()
    if original.exists() and lines != original.read_text(encoding="utf8").splitlines():
        raise ValueError("Template differs from course")
    out = lines[:lines.index("**После запуска**")]
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    out[2] += f" M1, Андреев С. В. и Лебедев А. Д., {stamp}"
    answers = [
        "Небольшие горизонтальные сдвиги при обучении могут улучшить распознавание смещённых объектов на Pet compact.",
        "Гипотеза проекта по M1. Эталонный прогноз подготовлен с помощью ИИ. Теория R1 — He et al., §3.1–3.2.",
        f"Без аугментации и равномерный сдвиг в пределах ±{c['max_shift_percent']}% ширины, заполнение RGB 128.",
        "Средняя balanced accuracy на +5% и +10% ширины, validation. Единица расчёта — фото. В основном сравнении оставляем ≥90% объекта на обоих уровнях. Учитываем зависимость серий.",
        f"Общие начальные веса, порядок train, Adam {c['lr']}, batch {c['batch_size']}, seed {c['seed']}. Контроль — clean на тех же ID, полный набор и логистическая регрессия M0.",
        c["forecast"], c["revision"],
        f"{c['epochs']} эпох без подбора лучшего состояния. Отдельная проверка восьми фото до 100% и CE < 0,1 или {c['debug_steps']} шагов. SHA-256 manifest {sha(MAN)}, конфигурация {sha(CFG)}."
    ]
    for i, a in zip([i for i,l in enumerate(out) if l.startswith("- ")], answers, strict=True):
        out[i] += " " + a
    BEFORE.write_text("\n".join(out)+"\n", encoding="utf8", newline="\n")
    print(BEFORE)


def step(model, optimizer, x, y):
    import torch
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss = torch.nn.functional.cross_entropy(model(x), y)
    if not torch.isfinite(loss):
        raise ArithmeticError("Non-finite loss")
    loss.backward()
    optimizer.step()
    return loss.item()


def evaluate(model, x, y):
    import torch
    model.eval()
    with torch.inference_mode():
        z = torch.cat([model(b) for b in x.split(32)])
        p = z.argmax(1)
        return torch.nn.functional.cross_entropy(z, y).item(), (p == y).float().mean().item(), p.tolist()


def benchmark(model, x):
    import torch
    import statistics
    model.eval()
    with torch.inference_mode():
        times = []
        for i in range(25):
            if x.is_cuda:
                torch.cuda.synchronize()
            t = time.perf_counter()
            model(x[:1])
            if x.is_cuda:
                torch.cuda.synchronize()
            times.append(1000*(time.perf_counter()-t))
    return statistics.median(times[5:])


def run(device):
    import torch
    import numpy as np
    import PIL
    from work.src.cnn import SmallCNN, spatial_checks
    from work.src.m1_data import inputs, schedule, load, view
    from work.src.data import read_rows
    from work.src.m1_results import aggregate, plots, finish_card
    if not BEFORE.exists():
        raise RuntimeError("Run python -m work.scripts.m1 plan first")
    c = config()
    before = BEFORE.read_text(encoding="utf8")
    if sha(CFG) not in before or sha(MAN) not in before:
        raise ValueError("Plan differs from config or manifest")
    if (OUT/"summary.json").exists():
        raise FileExistsError("Existing M1. Use verify or archive this run first.")
    base = verify_m0(lambda p: (WORK/p).read_bytes())
    rows = read_rows(MAN)
    root = WORK/"data/oxford-iiit-pet"
    tr, va = [load(root, rows, s) for s in ("train","validation")]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(min(4,torch.get_num_threads()))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.manual_seed(c["seed"])
    for folder in (OUT, CK):
        folder.mkdir(parents=True,exist_ok=True)
    start = datetime.now(timezone.utc).isoformat()
    seed_model = SmallCNN()
    initial = seed_model.state_dict()
    torch.save(initial, CK/"initial.pt")
    def fresh():
        m = SmallCNN()
        m.load_state_dict(initial)
        m.to(device)
        return m, torch.optim.Adam(m.parameters(), lr=c["lr"])
    def labels(samples):
        return torch.tensor([int(a[0]["class_id"]) for a in samples],device=device)
    y, yv = labels(tr), labels(va)
    x = inputs(tr,[0]*len(tr)).to(device)
    variants, keep, offsets = {}, {}, {}
    for level in c["eval_percent"]:
        views = [view(s, level) for s in va]
        variants[level] = torch.stack([t[0] for t in views]).to(device)
        keep[level] = [t[1] for t in views]
        offsets[level] = [t[2] for t in views]
    common = [all(k[i] >= 1-c["max_loss_fraction"] for k in keep.values()) for i in range(len(va))]
    ids = [i for k in range(4) for i in (y == k).nonzero().flatten().tolist()[:2]]
    if len(ids) != 8:
        raise ValueError("Expected 2 photos per class")
    m, opt = fresh()
    debug = []
    t0 = time.perf_counter()
    for i in range(1,c["debug_steps"]+1):
        step(m,opt,x[ids],y[ids])
        if i == 20:
            time20 = time.perf_counter()-t0
        if i == 1 or i%10 == 0 or i == c["debug_steps"]:
            loss,acc,_ = evaluate(m,x[ids],y[ids])
            debug.append(dict(step=i, loss=loss, accuracy=acc))
            if i>=20 and acc==1 and loss<.1:
                break
    table(OUT/"overfit.csv",debug)
    if acc < 1:
        raise RuntimeError("Eight-photo check failed. Inspect overfit.csv")
    print("Overfit",debug[-1],flush=True)
    info = dict(config=c, manifest_sha256=sha(MAN), before_sha256=sha(BEFORE), started=start,
                torch=str(torch.__version__), python=platform.python_version(), platform=platform.system(),
                numpy=np.__version__, pillow=PIL.__version__, device=device,
                hardware=torch.cuda.get_device_name(0) if device=="cuda" else platform.machine(),
                parameters=sum(p.numel() for p in seed_model.parameters()), debug=debug[-1],
                debug_ids=[tr[i][0]["image_id"] for i in ids], debug_20_seconds=time20,
                spatial=spatial_checks(), baseline=base["balanced_accuracy"], models={})
    orders = schedule(len(tr),c)
    save(OUT/"schedule.json", [{"ids":[tr[i][0]["image_id"] for i in order],
                               "shift_percent":aug} for order,aug in orders])
    info["order_sha256"] = sha(OUT/"schedule.json")
    history, pred = [], []
    for name in METHODS:
        m, opt = fresh()
        steps = 0
        t0 = time.perf_counter()
        for epoch,(order, aug) in enumerate(orders,1):
            xt = x[order] if name==METHODS[0] else inputs([tr[i] for i in order],aug).to(device)
            for bx,by in zip(xt.split(c["batch_size"]),y[order].split(c["batch_size"]),strict=True):
                step(m,opt,bx,by)
                steps += 1
            tl,ta,_ = evaluate(m,x,y)
            vl,va_acc,_ = evaluate(m,variants[0],yv)
            history.append(dict(method=name,epoch=epoch,steps=steps,train_loss=tl,
                                train_acc=ta,validation_loss=vl,validation_acc=va_acc))
        duration = time.perf_counter()-t0
        path = CK/(name+".pt")
        torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),config=c,method=name,
                        epoch=epoch,steps=steps,manifest_sha256=sha(MAN),
                        order_sha256=info["order_sha256"]),path)
        restored = SmallCNN().to(device)
        restored.load_state_dict(torch.load(path,weights_only=True,map_location=device)["model"])
        info["models"][name] = dict(seconds=duration,steps=steps,bytes=path.stat().st_size,
                                     inference_ms=benchmark(m,variants[0]),sha256=sha(path))
        for level, vx in variants.items():
            _,_,p = evaluate(m,vx,yv)
            if evaluate(restored,vx,yv)[2] != p:
                raise RuntimeError("Checkpoint verification failed")
            for j,(r,_,_) in enumerate(va):
                label = int(r["class_id"])
                pred.append(dict(run_id="M1-"+name,method=name,seed=c["seed"],split="validation",
                    image_id=r["image_id"],source_id=r["source_id"],class_id=label,
                    transform="shift" if level else "clean",level=level,y_true=label,y_pred=p[j],
                    correct=int(label==p[j]),eligible=int(common[j]),dx_pixels=offsets[level][j],
                    retained=keep[level][j],cropped_object=int(keep[level][j]<.9)))
        print(name,history[-1],flush=True)
    table(OUT/"history.csv",history)
    table(OUT/"predictions.csv",pred)
    info["scores"] = aggregate(pred)
    plots(OUT,history,info)
    finish_card(WORK,info)
    info["files"] = {p.name:sha(p) for p in OUT.iterdir() if p.suffix in (".png",".csv") or p.name=="schedule.json"}
    info["checkpoints"] = {p.name:sha(p) for p in CK.glob("*.pt")}
    info["card_sha256"] = sha(CARD)
    save(OUT/"summary.json",info)
    verify()


def verify(work=WORK):
    out = work/"results/m1"
    ck = work/"checkpoints/m1"
    man = work/"manifests/manifest.csv"
    before = work/"reports/M1_BEFORE.md"
    card = work/"reports/M1_EXPERIMENT_CARD.md"
    cfg = work/"configs/m1.json"
    from work.src.m1_results import aggregate
    info = read(out/"summary.json")
    expected = {"history.csv","atlas.csv","predictions.csv","overfit.csv","learning.png","robustness.png","schedule.json"}
    if set(info["files"])!=expected or set(info["checkpoints"])!={"cnn-plain.pt","cnn-shift.pt","initial.pt"}:
        raise ValueError("Invalid M1 file list")
    if read(man.with_suffix(".json"))["manifest_sha256"]!=sha(man):
        raise ValueError("Manifest sidecar mismatch")
    for path, digest in [(man,info["manifest_sha256"]),(before,info["before_sha256"]),
                         (card,info["card_sha256"])]+[(out/key,h) for key,h in info["files"].items()]:
        if sha(path) != digest:
            raise ValueError(f"Hash mismatch: {path}")
    if read(cfg)!=info["config"] or sha(cfg) not in before.read_text(encoding="utf8"):
        raise ValueError("Configuration changed")
    with (out/"predictions.csv").open(newline="",encoding="utf8") as f:
        pred = list(csv.DictReader(f))
    with man.open(newline="",encoding="utf8") as f:
        val = {r["image_id"]:(r["source_id"],int(r["class_id"])) for r in csv.DictReader(f)
               if r["split"]=="validation"}
    if aggregate(pred)!=info["scores"] or set(val)!={r["image_id"] for r in pred}:
        raise ValueError("Metrics or coverage mismatch")
    for r in pred:
        if val[r["image_id"]] != (r["source_id"],int(r["y_true"])):
            raise ValueError("Wrong validation identity")
    for key,h in info["checkpoints"].items():
        if (ck/key).exists() and sha(ck/key)!=h:
            raise ValueError("Wrong checkpoint: "+key)
    print("M1 verified:",len(pred),"predictions",info["scores"]["delta_pp"],"pp")
    return info


def review_archive(archive):
    """Проверка содержимого без извлечения чужих путей и чтения pickle."""
    expected = ["configs/m1.json", "manifests/manifest.csv", "manifests/manifest.json",
                "reports/M1_BEFORE.md", "reports/M1_EXPERIMENT_CARD.md"]
    expected += ["results/m1/"+f for f in ("summary.json","schedule.json","history.csv",
                 "atlas.csv","predictions.csv","overfit.csv","robustness.png","learning.png")]
    with ZipFile(archive) as z, tempfile.TemporaryDirectory() as tmp:
        if sorted(z.namelist()) != sorted(expected):
            raise ValueError("Unexpected M1 archive contents")
        for key in expected:
            target = Path(tmp)/key
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(z.read(key))
        return verify(Path(tmp))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("step", choices=["plan","run","verify","pack","reference","review"])
    parser.add_argument("--archive",type=Path,default=WORK/"M1_review.zip")
    parser.add_argument("--device",choices=["auto","cpu","cuda"],default="auto")
    args=parser.parse_args()
    if args.step=="review":
        review_archive(args.archive)
    elif args.step=="plan":
        plan()
    elif args.step=="run":
        run(args.device)
    elif args.step=="reference":
        verify(WORK.parent/"reference/m1")
    elif args.step=="verify":
        verify()
    else:
        info=verify()
        with ZipFile(WORK/"M1_review.zip","w",ZIP_DEFLATED) as z:
            for p in [CFG,MAN,MAN.with_suffix(".json"),BEFORE,CARD,OUT/"summary.json",
                      *(OUT/key for key in info["files"])]:
                z.write(p,p.relative_to(WORK))
