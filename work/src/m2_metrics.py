"""Пересчёт результатов M2 без загрузки моделей и изображений."""
from statistics import mean
from hashlib import sha256
import json

def stable_seed(*parts):
    payload = json.dumps(parts, ensure_ascii=False, separators=(",", ":"))
    return int.from_bytes(sha256(payload.encode()).digest()[:8], "big")

METHODS = ("pixels16","HOG-lite")
CONDITIONS = [("clean",0),("brightness",.7),("brightness",1.3),("rotate",10),("rotate",20),
              ("blur",.5),("blur",1.),("shift",5),("shift",10),("noise",.03),("noise",.08)]


def score(rows):
    matrix=[[0]*4 for _ in range(4)]
    for r in rows:
        matrix[int(r["y_true"])][int(r["y_pred"])]+=1
    if not all(map(sum,matrix)):
        raise ValueError("Missing validation class")
    return mean(row[i]/sum(row) for i,row in enumerate(matrix)),matrix


def summarize(rows, manifest):
    expected={r["image_id"]:(r["source_id"],int(r["class_id"])) for r in manifest if r["split"]=="validation"}
    groups={(m,t,float(l)):{} for m in METHODS for t,l in CONDITIONS}
    for r in rows:
        m,t,l,i=r["method"],r["transform"],float(r["level"]),r["image_id"]
        key=m,t,l
        y,p,keep=int(r["y_true"]),int(r["y_pred"]),float(r["retained"])
        if (key not in groups or i in groups[key] or r["split"]!="validation"
                or y not in range(4) or p not in range(4) or int(r["class_id"])!=y
                or expected.get(i)!=(r["source_id"],y) or int(r["correct"])!=int(y==p)
                or not 0<=keep<=1 or int(r["eligible"])!=int(keep>=.9)
                or int(r["cropped_object"])!=int(keep<.9)
                or (t not in ("rotate","shift") and keep!=1)
                or (t=="noise" and int(r["noise_seed"])!=stable_seed(i,t,l))):
            raise ValueError(f"Invalid record {key}, {i}")
        groups[key][i]=r
    if any(set(g)!=set(expected) for g in groups.values()):
        raise ValueError("Incomplete coverage")
    result=[]
    examples={"win":[],"loss":[]}
    for t,l in CONDITIONS:
        a,b=[groups[m,t,l] for m in METHODS]
        if any(float(a[i]["retained"])!=float(b[i]["retained"]) for i in a):
            raise ValueError("Different masks")
        ok=sorted(i for i in a if int(a[i]["eligible"]))
        for i in ok:
            diff=int(b[i]["correct"])-int(a[i]["correct"])
            if diff:
                examples["win" if diff>0 else "loss"].append(
                    dict(image_id=i,transform=t,level=l,true=int(a[i]["y_true"]),
                         pixels=int(a[i]["y_pred"]),hog=int(b[i]["y_pred"])))
        for scope,ids in [("eligible",ok),("full",sorted(a))]:
            for method in METHODS:
                g=groups[method,t,l]
                ba,cm=score(g[i] for i in ids)
                clean,_=score(groups[method,"clean",0][i] for i in ids)
                result.append(dict(method=method,transform=t,level=l,scope=scope,n=len(ids),
                     n_sources=len({g[i]["source_id"] for i in ids}),excluded=1-len(ok)/len(a),
                     subset_hash=sha256("\n".join(ids).encode()).hexdigest(),
                     ba=ba,clean=clean,delta_pp=100*(ba-clean),matrix=cm))
    averages=[mean(r["ba"] for r in result if r["transform"]=="brightness"
                   and r["scope"]=="eligible" and r["method"]==m) for m in METHODS]
    return dict(rows=result,brightness=averages,difference_pp=100*(averages[1]-averages[0]),
                examples={k:(v[0] if v else None) for k,v in examples.items()},
                counts={k:len(v) for k,v in examples.items()})
