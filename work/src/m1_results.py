"""Агрегация использует только стандартную библиотеку. Графики строятся при обучении."""
import csv
import hashlib
from statistics import mean

METHODS = ("cnn-plain","cnn-shift")


def aggregate(rows):
    by_id = {}
    seen = set()
    for r in rows:
        key = (r["method"], int(r["level"]), r["image_id"])
        y, p = int(r["y_true"]), int(r["y_pred"])
        if (r["split"] != "validation" or key in seen or key[0] not in METHODS
                or key[1] not in (0,5,10) or p not in range(4) or y not in range(4)
                or int(r["correct"]) != int(y==p)
                or int(r["cropped_object"]) != int(float(r["retained"])<.9)):
            raise ValueError(f"Invalid prediction {key}")
        seen.add(key)
        by_id.setdefault(key[2],[]).append(r)
    for records in by_id.values():
        allowed = int(all(float(r["retained"])>=.9 for r in records))
        if (len(records)!=6 or any(int(r["eligible"])!=allowed for r in records)
                or len({(r["source_id"],int(r["y_true"])) for r in records})!=1
                or len({(int(r["level"]),float(r["retained"]),int(r["dx_pixels"])) for r in records})!=3):
            raise ValueError("Incomplete or unpaired data")
    out = {}
    for subset in ("common","full"):
        data = [r for r in rows if subset=="full" or int(r["eligible"])]
        ids = sorted({r["image_id"] for r in data})
        out[subset] = dict(n=len(ids),sources=len({r["source_id"] for r in data}),
                           hash=hashlib.sha256("\n".join(ids).encode()).hexdigest())
        for method in METHODS:
            values = []
            for level in [0,5,10]:
                matrix = [[0]*4 for _ in range(4)]
                for r in data:
                    if r["method"]==method and int(r["level"])==level:
                        matrix[int(r["y_true"])][int(r["y_pred"])]+=1
                if not all(map(sum,matrix)):
                    raise ValueError("Missing validation class")
                score = mean(row[i]/sum(row) for i,row in enumerate(matrix))
                values.append(dict(level=level,ba=score,matrix=matrix,
                                   change_pp=100*(score-values[0]["ba"]) if values else 0.))
            out[subset][method] = values
    a,b = [mean(e["ba"] for e in out["common"][m][1:]) for m in METHODS]
    out["delta_pp"]=100*(b-a)
    out["clean_pp"]=100*(out["common"][METHODS[1]][0]["ba"]-out["common"][METHODS[0]][0]["ba"])
    out["cropped_counts"]=[sum(int(r["cropped_object"]) for r in rows
                              if r["method"]==METHODS[0] and int(r["level"])==l) for l in [0,5,10]]
    errors = sorted((r for r in rows if r["method"]==METHODS[1] and int(r["eligible"])
                     and not int(r["correct"]) and int(r["level"])>0),
                    key=lambda r:(r["image_id"],int(r["level"])))
    if errors:
        r=errors[0]
        names = ["Abyssinian","Bengal","beagle","pug"]
        out["example"]=f"{r['image_id']}, +{r['level']}%: {names[int(r['y_true'])]} → {names[int(r['y_pred'])]}."
    else:
        out["example"]="На выбранных сдвигах ошибок CNN со сдвигом не обнаружено. Контрпример с pooling приведён в ноутбуке."
    return out


def plots(folder, history, info):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = ["#214f88","#c34822"]
    labels = ["Без аугментации","С аугментацией"]
    fig,axes = plt.subplots(2,2,figsize=(10,6),layout="constrained",sharex=True)
    for i, method in enumerate(METHODS):
        h=[r for r in history if r["method"]==method]
        for j,key in enumerate(["loss","acc"]):
            ax=axes[j,i]
            for split,style,color in [("train","-",colors[0]),("validation","--",colors[1])]:
                ax.plot([e["epoch"] for e in h],[e[split+"_"+key] for e in h],
                        linestyle=style,color=color,marker="o",ms=3,label=split)
            ax.grid(alpha=.22)
            ax.set_ylabel("Cross-entropy" if j==0 else "Accuracy")
            if j: ax.set_xlabel("Эпоха")
            else:
                ax.set_title(labels[i])
                ax.legend()
    fig.suptitle("Оценка после каждой эпохи на исходных фото • train 120 / validation 40")
    fig.savefig(folder/"learning.png",dpi=130)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained",sharey=True)
    atlas=[]
    for ax,kind,title in zip(axes,["common","full"],["Общие допустимые фото","Все фото"]):
        scores=info["scores"][kind]
        for i,m in enumerate(METHODS):
            points=scores[m]
            ax.plot([e["level"] for e in points],[100*e["ba"] for e in points],
                    color=colors[i],marker="o" if not i else "s", label=labels[i],
                    linestyle="-" if not i else "--")
            model=info["models"][m]
            for e in points:
                for metric,key in [("balanced_accuracy","ba"),("difference_pp","change_pp")]:
                    atlas.append(["M1-"+m,m,info["config"]["seed"],"validation",scores["hash"],
                                  "clean" if not e["level"] else "shift",e["level"],metric,e[key],
                                  scores["sources"],model["steps"],model["seconds"],model["inference_ms"],
                                  f"{kind}, n_images={scores['n']}"])
        ax.set_title(f"{title} · n={scores['n']}")
        ax.set_xlabel("Сдвиг вправо, % ширины")
        ax.set_xticks([0,5,10])
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Balanced accuracy, %")
    fig.suptitle("Устойчивость классификации • validation • единица расчёта — фото")
    fig.savefig(folder/"robustness.png",dpi=130)
    plt.close(fig)
    with (folder/"atlas.csv").open("w",encoding="utf8",newline="") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow("run_id,method,seed,split,subset_hash,transform,level,metric,value,n_sources,train_steps,train_seconds,inference_ms,notes".split(","))
        writer.writerows(atlas)


def finish_card(work,info):
    path=work/"reports"
    before=(path/"M1_BEFORE.md").read_text(encoding="utf8")
    lines=(path/"M1_TEMPLATE.md").read_text(encoding="utf8").splitlines()
    lines=lines[lines.index("**После запуска**"):]
    s=info["scores"]
    c=info["config"]
    timing=" / ".join(f"{info['models'][m]['seconds']:.3f}" for m in METHODS)
    answers=[
        f"work/configs/m1.json, seed {c['seed']}, manifest {info['manifest_sha256']}. Старт {info['started']}, {info['device']}. Без / со сдвигом — {timing} с, включая оценку эпох.",
        f"На {s['common']['n']} фото из {s['full']['n']} разность со сдвигами минус без них {s['delta_pp']:+.2f} п.п., на clean {s['clean_pp']:+.2f} п.п. Один seed и небольшая validation, оценка разведочная. Внутри серии фото могут быть зависимы.",
        s["example"]+" MaxPool переносит пик с первого окна во второе при сдвиге на 1 px.",
        "Сдвиг меняет положение признаков относительно сетки pooling. Кроме того, серая полоса меняет статистику цвета и может влиять на классификацию.",
        "На validation сохранить те же сдвиги и заменить серое заполнение отражением. Отдельно измерить эффект чётных и нечётных сдвигов при одинаковом заполнении.",
        "В автоматическом сценарии использованы параметры зафиксированного плана. Проверка восьми фото проведена на отдельной модели."
    ]
    for i,a in zip([i for i,l in enumerate(lines) if l.startswith("- ")],answers,strict=True):
        lines[i]+=" "+a
    (path/"M1_EXPERIMENT_CARD.md").write_text(before+"\n".join(lines)+"\n",encoding="utf8",newline="\n")
