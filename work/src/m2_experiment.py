"""M2. Сравнение двух описаний при фиксированном протоколе."""
import csv
import hashlib
import pickle
import platform
import time
import warnings
import cv2
import numpy as np
import PIL
from PIL import Image
import sklearn
import skimage
from skimage.feature import hog
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from starter.make_manifest import digest, validate_manifest, CLASSES
from work.src.features import gray64, hog_lite, pixels, sobel, distort
from work.src.m2_metrics import CONDITIONS, METHODS, summarize


def table(path, data):
    with path.open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def load(root, rows, split):
    if split not in ("train","validation"):
        raise ValueError("M2 only permits train and validation")
    samples=[]
    for r in rows:
        if r["split"]!=split:
            continue
        if CLASSES[int(r["class_id"])]!=r["class_name"]:
            raise ValueError("Class mismatch")
        for key in ["image","mask"]:
            if digest(root/r[key+"_path"])!=r[key+"_sha256"]:
                raise ValueError("Wrong file: "+r["image_id"])
        with Image.open(root/r["image_path"]) as im, Image.open(root/r["mask_path"]) as mask:
            a,b=np.array(im.convert("RGB")),np.array(mask)
        if b.shape!=a.shape[:2] or not (b==1).any() or not np.isin(b,[1,2,3]).all():
            raise ValueError("Trimap mismatch")
        samples.append((r,a,b))
    return sorted(samples,key=lambda s:s[0]["image_id"])


def select(x,y,xv,yv,cfg):
    trials=[]
    best=None
    for C in sorted(cfg["C"]):
        model=make_pipeline(StandardScaler(),LogisticRegression(
            C=C,max_iter=cfg["max_iter"],solver="lbfgs",random_state=cfg["seed"]))
        start=time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("error",ConvergenceWarning)
            model.fit(x,y)
        dt=time.perf_counter()-start
        ba=float(balanced_accuracy_score(yv,model.predict(xv)))
        trials.append(dict(C=C,ba=ba,seconds=dt,iterations=int(model[-1].n_iter_.max())))
        if best is None or ba>best[0]:
            best=(ba,model,trials[-1])
    return best[1],best[2],trials


def benchmark(extract, model, images):
    a,b=[],[]
    for i in range(25):
        image=images[i%len(images)]
        t=time.perf_counter_ns()
        x=extract(image)
        t1=time.perf_counter_ns()
        model.predict(x[None])
        t2=time.perf_counter_ns()
        if i>=5:
            a.append((t1-t)/1e6)
            b.append((t2-t)/1e6)
    return float(np.median(a)),float(np.median(b))


def diagnostics(x,y):
    nx,ny=np.linalg.norm(x,axis=1),np.linalg.norm(y,axis=1)
    valid=(nx>0)&(ny>0)
    z=y[valid]/ny[valid,None]
    dots=(x[valid]/nx[valid,None]*z).sum(1)
    return dict(cosine=float(dots.mean()) if len(z) else None,
                cross_cosine=float((z@z.T)[np.triu_indices(len(z),1)].mean()) if len(z)>1 else None,
                mean_variance=float(z.var(axis=0).mean()) if len(z) else None,
                zero_vectors=int((ny==0).sum()))


def edge_rows(train,eps):
    first=[next(s for s in train if int(s[0]["class_id"])==k) for k in range(4)]
    panels=[]
    for r,rgb,_ in first:
        g=gray64(rgb)
        blur=cv2.GaussianBlur(g,(5,5),1.)
        mag=sobel(blur.astype(float))[2]
        panels.append((r["image_id"],[g,blur,mag]+[cv2.Canny(blur,a,b,apertureSize=3,L2gradient=True)
                                                 for a,b in [(50,100),(100,200)]]))
    comparisons=[]
    for r,rgb,_ in first[:3]:
        g=gray64(rgb)
        a=hog_lite(g,eps)
        b=hog(g,orientations=9,pixels_per_cell=(8,8),cells_per_block=(2,2),
              block_norm="L2",feature_vector=True,transform_sqrt=False)
        comparisons.append(dict(image_id=r["image_id"],size_lite=len(a),size_library=len(b),
             cosine=float(a@b/(np.linalg.norm(a)*np.linalg.norm(b))),l2=float(np.linalg.norm(a-b))))
    return panels,comparisons


def plots(out,panels,valid,s):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    def save(fig,name):
        fig.savefig(out/name,dpi=135,bbox_inches="tight")
        plt.close(fig)
    fig,axes=plt.subplots(4,5,figsize=(11,9),layout="constrained")
    vmax=max(v[2].max() for _,v in panels)
    for i,(ident,imgs) in enumerate(panels):
        for j,(ax,img) in enumerate(zip(axes[i],imgs)):
            ax.imshow(img,cmap="gray",vmin=0,vmax=vmax if j==2 else 255,interpolation="nearest")
            ax.set(xticks=[],yticks=[])
            if i==0:
                ax.set_title(["Grayscale","Gaussian σ=1","Модуль Собеля","Canny 50/100","Canny 100/200"][j])
            if not j:
                ax.set_ylabel(ident)
    fig.suptitle("Границы • первый train-снимок каждого класса • 64×64")
    save(fig,"edges.png")
    fig,ax=plt.subplots(figsize=(11,4.7),layout="constrained")
    for j,m in enumerate(METHODS):
        vals=[r for r in s["rows"] if r["scope"]=="eligible" and r["method"]==m]
        ax.bar(np.arange(11)+(.19 if j else -.19),[100*r["ba"] for r in vals],.38,
               color=("#325589","#c65622")[j],label=m)
    labels=["clean","×0,7","×1,3","+10°","+20°","σ 0,5","σ 1","5%","10%","σ 0,03","σ 0,08"]
    ax.set_xticks(range(11),[f"{a}\nn={r['n']}" for a,r in zip(labels,vals)])
    for k in [.5,2.5,4.5,6.5,8.5]:
        ax.axvline(k,color="#bbbbbb",lw=.6)
    ax.set_axisbelow(True)
    ax.grid(axis="y",alpha=.22)
    ax.set_ylim(0,max(60,ax.get_ylim()[1]*1.15))
    ax.set_ylabel("Balanced accuracy, %")
    ax.set_xlabel("Исходные  ·  яркость  ·  поворот  ·  размытие  ·  сдвиг  ·  шум")
    ax.legend(ncol=2)
    ax.set_title("Validation • допущенные фотографии на каждом уровне")
    save(fig,"accuracy.png")
    fig,axes=plt.subplots(2,3,figsize=(9,6),layout="constrained")
    for i,key in enumerate(["win","loss"]):
        e=s["examples"][key]
        for ax in axes[i]:
            ax.axis("off")
        if not e:
            axes[i,1].text(.5,.5,"Пример не найден",ha="center")
            continue
        r,img,mask=next(a for a in valid if a[0]["image_id"]==e["image_id"])
        x=distort(img,mask,e["transform"],e["level"],e["image_id"])[0]
        for j,im in enumerate([x,pixels(x).reshape(16,16,3),gray64(x)]):
            axes[i,j].imshow(im,interpolation="nearest",cmap="gray")
            axes[i,j].set_title([e["image_id"]+" · "+e["transform"],"Pixels → "+CLASSES[e["pixels"]],
                                "HOG-lite → "+CLASSES[e["hog"]]][j])
    fig.suptitle("Validation • первая победа и первая ошибка HOG-lite относительно pixels")
    save(fig,"examples.png")
    fig,axes=plt.subplots(4,5,figsize=(10,8),layout="constrained")
    for i in range(4):
        r,img,mask=next(a for a in valid if int(a[0]["class_id"])==i)
        for ax,(t,l) in zip(axes[i],[("clean",0),("rotate",10),("rotate",20),("shift",5),("shift",10)]):
            x,k,_=distort(img,mask,t,l,r["image_id"])
            ax.imshow(x)
            ax.set(xticks=[],yticks=[])
            ax.set_title(f"{t} {l} · {k:.1%}",fontsize=9,color="#aa2500" if k<.9 else "#20465f")
        axes[i,0].set_ylabel(r["image_id"])
    fig.suptitle("Validation • первый ID каждой породы • доля сохранённой площади")
    save(fig,"geometry.png")


def experiment(work,cfg,started):
    with threadpool_limits(limits=1):
        cv2.setNumThreads(1)
        return measure(work,cfg,started)


def measure(work,cfg,started):
    start=time.perf_counter()
    out,ck=work/"results/m2",work/"checkpoints/m2"
    ck.mkdir(parents=True,exist_ok=True)
    with (work/"manifests/manifest.csv").open(newline="",encoding="utf8") as f:
        rows=list(csv.DictReader(f))
    validate_manifest(rows)
    train,valid=[load(work/"data/oxford-iiit-pet",rows,k) for k in ("train","validation")]
    y,yv=[np.array([int(r["class_id"]) for r,_,_ in ss]) for ss in (train,valid)]
    info=dict(config=cfg,started=started,system=platform.platform(),python=platform.python_version(),
              versions=dict(numpy=np.__version__,sklearn=sklearn.__version__,skimage=skimage.__version__,
                            opencv=cv2.__version__,pillow=PIL.__version__),models={},train=len(y),validation=len(yv))
    panels,comp=edge_rows(train,cfg["eps"])
    table(out/"library.csv",comp)
    clean,models={},{}
    grid,pred,controls,features=[],[],[],[]
    extractors=dict(zip(METHODS,[pixels,lambda a:hog_lite(gray64(a),cfg["eps"])]))
    for m,extract in extractors.items():
        x,xv=[np.stack([extract(a) for _,a,_ in ss]) for ss in (train,valid)]
        clean[m]=xv
        model,selected,tries=select(x,y,xv,yv,cfg)
        models[m]=model
        grid.extend(dict(method=m,split="validation",transform="clean",**r) for r in tries)
        path=ck/(m+".pkl")
        path.write_bytes(pickle.dumps(model))
        # Загружаем только что созданный локально объект.
        assert np.array_equal(pickle.loads(path.read_bytes()).predict(xv),model.predict(xv))
        ms,full=benchmark(extract,model,[a for _,a,_ in valid])
        info["models"][m]=dict(**selected,extract_ms=ms,inference_ms=full,dimension=x.shape[1],
              train_seconds=sum(t["seconds"] for t in tries),parameters=int(model[-1].coef_.size+model[-1].intercept_.size),
              bytes=path.stat().st_size,sha256=digest(path))
    table(out/"grid.csv",grid)
    for t,l in CONDITIONS+[("gray_background",0),("background_only",0)]:
        views=[distort(a,b,t,l,r["image_id"]) for r,a,b in valid]
        for m,extract in extractors.items():
            z=clean[m] if t=="clean" else np.stack([extract(a) for a,_,_ in views])
            p=models[m].predict(z)
            if t in ("gray_background","background_only"):
                conf=models[m].predict_proba(z).max(1)
                clean_p=models[m].predict(clean[m])
                for i,(r,_,_) in enumerate(valid):
                    controls.append(dict(method=m,image_id=r["image_id"],condition=t,
                          y_pred=p[i],clean_pred=clean_p[i],confidence=conf[i],changed=int(p[i]!=clean_p[i]),
                          correct=int(yv[i]==p[i]) if t=="gray_background" else "NA"))
                continue
            ok=np.array([v[1]>=.9 for v in views])
            features.append(dict(method=m,transform=t,level=l,n=int(ok.sum()),**diagnostics(clean[m][ok],z[ok])))
            for i,(r,_,_) in enumerate(valid):
                pred.append(dict(run_id="M2-"+m,method=m,seed=cfg["seed"],split="validation",
                    image_id=r["image_id"],source_id=r["source_id"],class_id=yv[i],transform=t,level=l,
                    y_true=yv[i],y_pred=p[i],correct=int(yv[i]==p[i]),eligible=int(ok[i]),
                    cropped_object=int(not ok[i]),retained=views[i][1],noise_seed=views[i][2]))
    table(out/"features.csv",features)
    table(out/"predictions.csv",pred)
    table(out/"controls.csv",controls)
    s=summarize(pred,rows)
    info["scores"]=s
    atlas=[]
    for r in s["rows"]:
        m=r["method"]
        model=info["models"][m]
        for metric,field in [("balanced_accuracy","ba"),("difference_pp","delta_pp")]:
            atlas.append(dict(run_id="M2-"+m,method=m,seed=cfg["seed"],split="validation",
                    subset_hash=r["subset_hash"],transform=r["transform"],level=r["level"],
                    metric=metric,value=r[field],n_sources=r["n_sources"],train_steps=model["iterations"],
                    train_seconds=model["seconds"],inference_ms=model["inference_ms"],
                    notes=f"{r['scope']}, n_images={r['n']}, C={model['C']}"))
    table(out/"atlas.csv",atlas)
    plots(out,panels,valid,s)
    info["seconds"]=time.perf_counter()-start
    return info
