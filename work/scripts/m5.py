"""M5: plan, run, verify, pack, reference and review."""
import argparse
import csv
import tempfile
import time
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np
from work.scripts.m3 import WORK,stamp,require,verify_m0,read,sha,rows
from work.scripts.m4 import fill,save,same

CFG=WORK/'configs/m5.json'
MAN=WORK/'manifests/manifest.csv'
OUT=WORK/'results/m5'
BEFORE=WORK/'reports/M5_BEFORE.md'
CARD=WORK/'reports/M5_EXPERIMENT_CARD.md'
TEMPLATE=WORK/'reports/M5_TEMPLATE.md'
FILES=['configs/m5.json','reports/M5_BEFORE.md','reports/M5_EXPERIMENT_CARD.md',
       'manifests/manifest.csv','manifests/manifest.json']+['results/m5/'+n for n in
       'plan.json run.json masks.npz summary.json images.csv shifts.csv candidates.json atlas.csv panels.png geometry.png nms.png pr.png'.split()]
INDEX='results/m5/hashes.json'


def select(manifest):
    chosen=[]
    for k in range(4):
        group=sorted([r for r in manifest if r['split']=='validation' and int(r['class_id'])==k],
                     key=lambda r:r['image_id'])
        require(len(group)==10,'Expected M0 compact')
        chosen.extend(group[:5])
    require(len(set(r['image_id'] for r in chosen))==20,'Duplicate ID')
    return chosen


def plan():
    require(not OUT.exists() and not BEFORE.exists() and not CARD.exists(),'Plan exists')
    verify_m0(lambda p:(WORK/p).read_bytes())
    original=WORK.parent/'course/templates/EXPERIMENT_CARD.md'
    require(not original.exists() or sha(original)==sha(TEMPLATE),'Course template changed')
    cfg=read(CFG)
    template=TEMPLATE.read_text(encoding='utf8').split('**После запуска**')[0]
    text=fill(template.replace('дата:', 'дата: M5, Андреев С. В. и Лебедев А. Д., '+stamp()),[
        'На validation Pet compact готовая сегментация cat/dog улучшает локализацию всего животного.',
        'Прогноз с помощью ИИ. Документация torchvision LR-ASPP. R6 и R9 используются для разбора архитектур.',
        'Маска LR-ASPP против полностью заполненной маски. Геометрический контроль — сдвиги на 5% и 10% ширины.',
        'Среднее foreground IoU по фотографиям validation без trimap=3. Единица анализа — фотография.',
        'Первые пять image_id в каждой породе по лексикографическому порядку. Панели — худшая маска LR-ASPP каждой породы, при ничьей меньший ID. Порог AP 0,5.',
        cfg['forecast'],cfg['revision'],
        '20 исходников и 40 сдвигов, без подбора и обучения. Отдельно 5 прогревов и 20 замеров на первом фото.'])
    selected=select(rows(MAN))
    OUT.mkdir(parents=True)
    BEFORE.write_text(text,encoding='utf8',newline='\n')
    save(OUT/'plan.json',dict(ids=[r['image_id'] for r in selected],manifest=sha(MAN),
                              config=sha(CFG),before=sha(BEFORE)))
    print('M5 plan saved',len(selected))


def check(base):
    config=base/'configs/m5.json'
    man=base/'manifests/manifest.csv'
    p=read(base/'results/m5/plan.json')
    selected=select(rows(man))
    c=read(config)
    require(p['ids']==[r['image_id'] for r in selected] and p['before']==sha(base/'reports/M5_BEFORE.md')
            and p['manifest']==sha(man)==read(man.with_suffix('.json'))['manifest_sha256']
            and p['config']==sha(config),'Plan changed')
    require((c['seed'],c['per_class'],c['shifts'],c['split'])==(17,5,[5,10],'validation'),'Protocol')
    return selected


def measure(device):
    import torch
    from work.src.m5_model import infer,WEIGHTS
    require(not CARD.exists() and not (WORK/INDEX).exists(),'Run already finished')
    require(str(WEIGHTS)==read(CFG)['weights'],'Weights mismatch')
    selected=check(WORK)
    if device=='auto':
        device='cuda' if torch.cuda.is_available() else 'cpu'
    start,t=stamp(),time.perf_counter()
    data,images,info=infer(WORK,selected,device)
    info.update(started=start,seconds=time.perf_counter()-t)
    save(OUT/'run.json',info)
    np.savez_compressed(OUT/'masks.npz',**data)
    return selected,data,images,info


def write_card(stats,clean,info):
    a,b=stats['clean'].values()
    worst=min((r for r in clean if r['method']=='LR-ASPP'),key=lambda r:r['box_iou'])
    after=TEMPLATE.read_text(encoding='utf8').split('**После запуска**')[1]
    body=fill(after.strip(),[
        f"work/configs/m5.json, seed 17, manifest {sha(MAN)}, {info['started']}, {info['seconds']:.2f} с с загрузкой и прогревом.",
        f"Средний IoU {a['iou']:.2%} против {b['iou']:.2%}, разность {100*(a['iou']-b['iou']):+.2f} п.п. Только 20 фотографий validation, повторные сдвиги зависимы.",
        f"{worst['image_id']} — IoU маски {worst['iou']:.3f}, рамки {worst['box_iou']:.3f}.",
        'Удалённый ложный фрагмент может расширить рамку. Пропуск лап или хвоста, напротив, может сузить её.',
        'Сравнить рамку всей маски и крупнейшей связной компоненты на тех же изображениях, отдельно измерить пропуски частей тела.',
        'Запланированные уровни выполнены. Отдельный стенд NMS не участвует в AP.'])
    CARD.write_text(BEFORE.read_text(encoding='utf8')+'\n**После запуска**\n\n'+body,
                    encoding='utf8',newline='\n')


def as_csv(items):
    return [{k:'NA' if v is None else str(v) for k,v in row.items()} for row in items]


def finish(selected,data,images,info):
    from work.src.m5_eval import summarize
    from work.src.m5_plots import draw
    stats,clean,shifts,demo,atlas=summarize(selected,data,info)
    save(OUT/'summary.json',stats)
    save(OUT/'candidates.json',demo)
    for name,items in [('images',clean),('shifts',shifts),('atlas',atlas)]:
        with (OUT/(name+'.csv')).open('w',encoding='utf8',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(items[0]),lineterminator='\n')
            writer.writeheader()
            writer.writerows(as_csv(items))
    draw(OUT,selected,data,images,stats,clean,shifts,demo)
    write_card(stats,clean,info)
    save(WORK/INDEX,{k:sha(WORK/k) for k in FILES})
    verify()


def verify(base=WORK):
    from work.src.m5_eval import summarize
    require(read(base/INDEX)=={k:sha(base/k) for k in FILES},'M5 file hash mismatch')
    selected=check(base)
    out=base/'results/m5'
    info=read(out/'run.json')
    require(info['weights']==read(base/'configs/m5.json')['weights']
            and info['sha256'].startswith('d234d4ea') and len(info['categories'])==21
            and {'cat','dog'}<=set(info['categories']),'Wrong weights')
    with np.load(out/'masks.npz',allow_pickle=False) as data:
        stats,clean,shifts,demo,atlas=summarize(selected,dict(data),info)
    require(same(stats,read(out/'summary.json')) and demo==read(out/'candidates.json'),'Summary mismatch')
    for name,items in [('images',clean),('shifts',shifts),('atlas',atlas)]:
        saved=rows(out/(name+'.csv'))
        require(len(items)==len(saved),'Coverage')
        for left,right in zip(saved,as_csv(items)):
            for k,v in right.items():
                if left[k]!=v:
                    require(same(float(left[k]),float(v)),name+' mismatch')
    print('M5 OK · 20 validation images · 40 shifts · 2 methods')
    return stats


def review(path):
    with ZipFile(path) as z,tempfile.TemporaryDirectory() as tmp:
        require(sorted(z.namelist())==sorted(FILES+[INDEX]),'Archive contents')
        for k in FILES+[INDEX]:
            f=Path(tmp)/k
            f.parent.mkdir(parents=True,exist_ok=True)
            f.write_bytes(z.read(k))
        return verify(Path(tmp))


def pack():
    verify()
    path=WORK/'M5_review.zip'
    with ZipFile(path,'w',ZIP_DEFLATED) as z:
        for key in FILES+[INDEX]:
            z.write(WORK/key,key)
    review(path)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('step',choices=['plan','run','verify','reference','pack','review'])
    cli.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    cli.add_argument('--archive',type=Path,default=WORK/'M5_review.zip')
    args=cli.parse_args()
    actions=dict(plan=plan,run=lambda:finish(*measure(args.device)),verify=verify,
                 reference=lambda:verify(WORK.parent/'reference/m5'),pack=pack,review=lambda:review(args.archive))
    actions[args.step]()
