"""M4 entry point. Keep the control example separate from personal runs."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import tempfile
from work.scripts.m1 import verify as verify_m1
from work.scripts.m2 import sha,read,rows
from work.scripts.m3 import WORK,stamp,require
from work.src.m2_metrics import CONDITIONS

OUT=WORK/'results/m4'
CFG=WORK/'configs/m4.json'
MAN=WORK/'manifests/manifest.csv'
BEFORE=WORK/'reports/M4_BEFORE.md'
CARD=WORK/'reports/M4_EXPERIMENT_CARD.md'


def save(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8',newline='\n')


def fill(text,answers):
    lines=text.splitlines()
    for i,a in zip([i for i,l in enumerate(lines) if l.startswith('- ')],answers,strict=True):
        lines[i]+=' '+a
    return '\n'.join(lines)+'\n'


def inputs():
    verify_m1(WORK)
    old=read(WORK/'results/m1/summary.json')
    c=read(CFG)
    require(c['batch']==old['config']['batch_size']==32 and c['epochs']==old['config']['epochs']==10
            and c['seed']==old['config']['seed'] and old['models']['cnn-plain']['steps']==40,'M1 budget')
    return dict(manifest=sha(MAN),config=sha(CFG),schedule=sha(WORK/'results/m1/schedule.json'),
                checkpoints={n:sha(WORK/'checkpoints/m1'/n) for n in ['initial.pt','cnn-plain.pt']})


def plan():
    require(not BEFORE.exists() and not CARD.exists() and not OUT.exists(),'Preserve earlier run')
    p=inputs()
    c=read(CFG)
    template=WORK/'reports/M4_TEMPLATE.md'
    original=WORK.parent/'course/templates/EXPERIMENT_CARD.md'
    require(not original.exists() or sha(original)==sha(template),'Template mismatch')
    body=template.read_text(encoding='utf8').split('**После запуска**')[0]
    body=body.replace('дата:', 'дата: M4, Андреев С. В. и Лебедев А. Д., '+stamp())
    text=fill(body,[
        'Два вида одного train-фото могут дать полезную для поиска породы инвариантность на Pet compact.',
        'Прогноз с помощью ИИ. Chen et al. (2020), §2 и §3. Radford et al. (2021), рис. 1.',
        'Случайный и контрастивный энкодеры одной инициализации. Абляция контрастивного обучения без изменения яркости.',
        'Macro precision@5, validation, единица — фото запроса. Сначала среднее по породе, затем по четырём породам.',
        '120 train в чистой галерее, 40 запросов. Контроли — supervised без сдвигов, константа, frozen CLIP. Три лучших и три худших запроса CLIP, ничьи по ID.',
        c['forecast'],c['revise'],
        'По 40 обновлений на обучаемый CNN, 10 эпох, batch 32, без ранней остановки. C и три шаблона выбираются по clean-validation BA. При равенстве первый из списка.'])
    OUT.mkdir(parents=True)
    BEFORE.write_text(text,encoding='utf8',newline='\n')
    save(OUT/'plan.json',dict(**p,before=sha(BEFORE)))
    print('M4 plan saved')


TABLES=['predictions.csv','queries.csv','atlas.csv','controls.csv']
ART=['plan.json','run.json','features.npz','metrics.json','variances.json',
     'heatmap.png','neighbors.png','curves.png',*TABLES]
FILES=['configs/m4.json','manifests/manifest.csv','manifests/manifest.json',
       'reports/M4_BEFORE.md','reports/M4_EXPERIMENT_CARD.md']+['results/m4/'+k for k in ART]
INDEX='results/m4/hashes.json'


def complete(info,metrics,q):
    from work.src.m4_eval import examples
    clean={r['name']:r for r in metrics if r['scope']=='eligible' and r['transform']=='clean'}
    delta=100*(clean['contrastive']['p5']-clean['random']['p5'])
    case=examples(q)[3]
    template=(WORK/'reports/M4_TEMPLATE.md').read_text(encoding='utf8').split('**После запуска**')[1]
    answers=[
        f"work/configs/m4.json, seed 17, manifest {sha(MAN)}, {info['started']}, обучение SimCLR {info['cost']['contrastive']['seconds']:.2f} с.",
        f"Разность macro P@5 {delta:+.2f} п.п. Контрастивная CNN {clean['contrastive']['p5']:.2%}, случайная {clean['random']['p5']:.2%}, без яркости {clean['shift-only']['p5']:.2%}. Один seed и 40 запросов, вывод разведочный.",
        f"CLIP, {case['image_id']}, P@5 = {float(case['precision5']):.2f}. Первые соседи — {case['neighbors']}.",
        'Негативы одной породы могут расходиться. Другой механизм — опора на фон или цвет вместо формы.',
        'При одинаковых шагах сравнить контролируемые замены фона с обычным обучением и измерить P@5 на тех же запросах.',
        'Фиксированная сетка выполнена. Контроль без изменения яркости использует те же сдвиги.']
    CARD.write_text(BEFORE.read_text(encoding='utf8')+'\n**После запуска**\n'+fill(template.strip(),answers),
                    encoding='utf8',newline='\n')


def finish(f,info,train,val):
    import csv
    from work.src.m4_eval import score
    from work.src.m4_plots import draw
    metrics,p,q,atlas,controls,variances=score(f,info,rows(MAN))
    for name,table in zip(TABLES,[p,q,atlas,controls]):
        with (OUT/name).open('w',encoding='utf8',newline='') as handle:
            writer=csv.DictWriter(handle,fieldnames=list(table[0]),lineterminator='\n')
            writer.writeheader()
            writer.writerows(table)
    save(OUT/'metrics.json',metrics)
    save(OUT/'variances.json',variances)
    draw(OUT,f,info,train,val,q,metrics)
    complete(info,metrics,q)
    save(WORK/INDEX,{k:sha(WORK/k) for k in FILES})
    verify()


def run(device,folder):
    import torch
    from threadpoolctl import threadpool_limits
    from work.src.m4_train import experiment
    require(not (WORK/INDEX).exists() and not CARD.exists(),'Finished run. Use verify.')
    require(read(OUT/'plan.json')==dict(**inputs(),before=sha(BEFORE)),'Changed plan')
    if device=='auto':
        device='cuda' if torch.cuda.is_available() else 'cpu'
    with threadpool_limits(limits=1):
        start=stamp()
        f,info,train,val=experiment(WORK,read(CFG),device,folder)
        info['started']=start
        save(OUT/'run.json',info)
        finish(f,info,train,val)


def same(a,b):
    import math
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    if isinstance(a,float):
        return b is not None and math.isclose(a,b,abs_tol=1e-10,rel_tol=1e-8)
    return a==b


def verify(base=WORK):
    import numpy as np
    from work.src.m4_eval import score
    out=base/'results/m4'
    require(read(base/INDEX)=={k:sha(base/k) for k in FILES},'SHA mismatch')
    plan=read(out/'plan.json')
    man=base/'manifests/manifest.csv'
    require(sha(man)==plan['manifest']==read(man.with_suffix('.json'))['manifest_sha256']
            and sha(base/'configs/m4.json')==plan['config']
            and sha(base/'reports/M4_BEFORE.md')==plan['before'],'Plan mismatch')
    info=read(out/'run.json')
    require([info['cost'][m]['steps'] for m in ['random','supervised','contrastive','shift-only']]==[0,40,40,40],
            'Budget mismatch')
    for method,probe in info['probes'].items():
        require(probe['C']==[.1,1,10][int(np.argmax(probe['grid']))],'Wrong C')
    for k,h in info['weights'].items():
        path=base/'checkpoints/m4'/k
        require(Path(k).name==k and (not path.exists() or sha(path)==h),'Checkpoint mismatch')
    with np.load(out/'features.npz',allow_pickle=False) as data:
        m,p,q,a,c,v=score(dict(data),info,rows(man))
    require(same(m,read(out/'metrics.json')) and same(v,read(out/'variances.json')),'Metric mismatch')
    for path,table in zip(TABLES,[p,q,a,c]):
        saved=rows(out/path)
        require(len(saved)==len(table),'Coverage')
        for row,raw in zip(saved,table):
            require(all(str(x)==row[k] or (isinstance(x,float) and same(x,float(row[k])))
                        for k,x in raw.items()),'Mismatch '+path)
    print('M4 OK ·',len(p),'predictions ·',len(q),'queries · validation')
    return info


def review(path):
    with ZipFile(path) as z,tempfile.TemporaryDirectory() as tmp:
        require(sorted(z.namelist())==sorted(FILES+[INDEX]),'Unexpected archive')
        for k in FILES+[INDEX]:
            f=Path(tmp)/k
            f.parent.mkdir(parents=True,exist_ok=True)
            f.write_bytes(z.read(k))
        return verify(Path(tmp))


def pack():
    verify()
    path=WORK/'M4_review.zip'
    with ZipFile(path,'w',ZIP_DEFLATED) as z:
        for k in FILES+[INDEX]:
            z.write(WORK/k,k)
    review(path)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('step',choices=['plan','run','verify','reference','pack','review'])
    cli.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    cli.add_argument('--clip-dir',type=Path)
    cli.add_argument('--archive',type=Path,default=WORK/'M4_review.zip')
    args=cli.parse_args()
    actions=dict(plan=plan,run=lambda:run(args.device,args.clip_dir),verify=verify,
                 reference=lambda:verify(WORK.parent/'reference/m4'),pack=pack,review=lambda:review(args.archive))
    actions[args.step]()
