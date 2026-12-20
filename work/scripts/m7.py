"""M7: small synthetic experiments without Pet, GPU or model downloads."""
import argparse
import csv
import platform
import tempfile
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np
from work.scripts.m3 import WORK,stamp,require,sha,read,rows
from work.scripts.m4 import fill,save

OUT=WORK/'results/m7'
CFG=WORK/'configs/m7.json'
BEFORE=WORK/'reports/M7_BEFORE.md'
CARD=WORK/'reports/M7_EXPERIMENT_CARD.md'
TEMPLATE=WORK/'reports/M7_TEMPLATE.md'
from work.scripts.m3 import verify_m0
from work.src.m7_eval import summary,error
MAN=WORK/'manifests/manifest.csv'
FILES=['configs/m7.json','reports/M7_BEFORE.md','reports/M7_EXPERIMENT_CARD.md',
       'manifests/manifest.csv','manifests/manifest.json']+['results/m7/'+n for n in
       'plan.json run.json arrays.npz summary.json images.csv recon.png prior.png gan.png history.png'.split()]
INDEX='results/m7/hashes.json'


def groups(man):
    result=[]
    for split,n in [('train',120),('validation',40)]:
        records=sorted([r for r in rows(man) if r['split']==split],key=lambda r:(int(r['class_id']),r['image_id']))
        require(len(records)==n and all(sum(int(r['class_id'])==k for r in records)==n//4 for k in range(4)),'Expected compact split')
        result.append(records)
    require(not set(r['source_id'] for r in result[0]).intersection(r['source_id'] for r in result[1]),'Source leakage')
    return result


def plan():
    require(not OUT.exists() and not BEFORE.exists() and not CARD.exists(),'Plan exists')
    verify_m0(lambda p:(WORK/p).read_bytes())
    original=WORK.parent/'course/templates/EXPERIMENT_CARD.md'
    require(not original.exists() or sha(original)==sha(TEMPLATE),'Course template changed')
    c=read(CFG)
    body=TEMPLATE.read_text(encoding='utf8').split('**После запуска**')[0]
    text=fill(body.replace('дата:', 'дата: M7, Андреев С. В. и Лебедев А. Д., '+stamp()),[
        'На Pet compact качество реконструкции само по себе не удостоверяет качество выборки из prior.',
        'R10, Kingma и Welling. R11, Goodfellow и соавторы. Прогноз составлен с ИИ.',
        'β=0 против β=1. Линейный ориентир PCA-8. Отдельно GAN на восьми компонентах.',
        'Половина суммы квадратов на одно validation-фото при z=μ. Для GAN число покрытых мод и доля вне мод.',
        'Seed 17, одинаковые веса на старте, порядок батчей и шум. Первые два ID каждой породы по алфавиту на панели. Все 40 фото в оценке.',
        c['forecast'],c['revision'],
        '15 эпох по 4 шага у каждого VAE, 500 пар D/G. Только последняя итерация.'])
    _,val=groups(MAN)
    OUT.mkdir(parents=True)
    BEFORE.write_text(text,encoding='utf8',newline='\n')
    save(OUT/'plan.json',dict(config=sha(CFG),before=sha(BEFORE),manifest=sha(MAN),ids=[r['image_id'] for r in val]))
    print('M7 plan saved')


def check(base):
    man=base/'manifests/manifest.csv'
    cfg=base/'configs/m7.json'
    c=read(cfg)
    p=read(base/'results/m7/plan.json')
    train,val=groups(man)
    require(p['config']==sha(cfg) and p['before']==sha(base/'reports/M7_BEFORE.md')
            and p['manifest']==sha(man)==read(man.with_suffix('.json'))['manifest_sha256']
            and p['ids']==[r['image_id'] for r in val],'Plan changed')
    require([c[k] for k in ('seed','epochs','steps','lr','vae_batch','gan_batch')]==[17,15,500,.001,32,128],'Protocol')
    return c,train,val


def complete(s,info):
    after=TEMPLATE.read_text(encoding='utf8').split('**После запуска**')[1]
    body=fill(after.strip(),[
        f"work/configs/m7.json, seed 17, {info['start']}. SHA-256 manifest {sha(MAN)}.",
        f"Средняя половина SSE для PCA, β=0 и β=1 равна {s['pca']['mean']:.4f}, {s['b0']['mean']:.4f}, {s['b1']['mean']:.4f}. GAN покрыл {s['fake']['covered']}/8. Один seed, разброс по фото приведён в отчёте.",
        f"Вне мод у генератора {s['fake']['outside']:.1%} против {s['real']['outside']:.1%} у реальных точек. Покрытие не контролирует всю массу.",
        'Возможна потеря информации из-за штрафа KL. Возможна недостаточная оптимизация обеих моделей за 60 шагов.',
        'На тех же validation-фото перемешать μ между изображениями и измерить рост ошибки без дополнительного обучения.',
        'Основной бюджет соблюдён. Дополнительно измерено сходство выборок с ближайшими train-фото.'])
    CARD.write_text(BEFORE.read_text(encoding='utf8')+'\n**После запуска**\n\n'+body,encoding='utf8',newline='\n')


def metrics(a,train,val):
    for split,records in [('train',train),('validation',val)]:
        for i,r in enumerate(records):
            row={k:r[k] for k in ('image_id','source_id','split','class_name')}
            row.update(transform='L-bilinear-16x16-div255',seed='17')
            for name in ('pca','b0','b1'):
                row[name]=format(error(a['val'][i],a[name][i]),'.7g') if split=='validation' else 'NA'
            yield row


def run():
    from work.src.m7_train import thumbnails,fit
    from work.src.m7_plots import draw
    import time,torch,sklearn
    require(not CARD.exists() and not (WORK/INDEX).exists(),'M7 finished. Use verify.')
    c,train,val=check(WORK)
    start=stamp()
    t=time.perf_counter()
    x,y=[thumbnails(WORK/'data/oxford-iiit-pet',part) for part in (train,val)]
    a=fit(x,y,c,WORK/'checkpoints/m7')
    info=dict(start=start,seconds=time.perf_counter()-t,system=platform.platform(),torch=str(torch.__version__),
              python=platform.python_version(),numpy=np.__version__,sklearn=sklearn.__version__,device='CPU')
    np.savez_compressed(OUT/'arrays.npz',**a)
    s=summary(a)
    save(OUT/'summary.json',s)
    save(OUT/'run.json',info)
    records=list(metrics(a,train,val))
    with (OUT/'images.csv').open('w',encoding='utf8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(records[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)
    draw(OUT,a,s,val)
    complete(s,info)
    save(WORK/INDEX,{k:sha(WORK/k) for k in FILES})
    verify()


def verify(base=WORK):
    from work.scripts.m6 import compare
    from starter.protocol import eight_gaussians
    require(read(base/INDEX)=={k:sha(base/k) for k in FILES},'Artifact hash mismatch')
    c,train,val=check(base)
    out=base/'results/m7'
    with np.load(out/'arrays.npz',allow_pickle=False) as data:
        a=dict(data)
    require(all(np.isfinite(v).all() for v in a.values()),'Nonfinite values')
    require(a['train'].shape==(120,256) and a['val'].shape==(40,256),'Pet sizes')
    require(a['gan_history'].shape==(500,2) and all(a[k+'_history'].shape==(15,3) for k in ['b0','b1']),'Budget')
    require(np.array_equal(a['real'],eight_gaussians(1000,18)[0]),'Real sample')
    require(np.array_equal(a['delta']>0,[False,True,True,False]),'Wrong parameters updated')
    require(np.allclose(a['center'],a['train'].mean(0),atol=1e-5),'PCA train mean')
    axes=a['axes']
    require(np.allclose((a['val']-a['center'])@axes.T@axes+a['center'],a['pca'],atol=1e-5),'Projection')
    require(rows(out/'images.csv')==list(metrics(a,train,val)),'Per-image mismatch')
    s=read(out/'summary.json')
    require(compare(summary(a),s),'Recomputed results mismatch')
    print('M7 OK · 120 train · 40 validation · 2 × 60 VAE · 500 D/G')
    return s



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
    path=WORK/'M7_review.zip'
    with ZipFile(path,'w',ZIP_DEFLATED) as z:
        for key in FILES+[INDEX]:
            z.write(WORK/key,key)
    review(path)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('step',choices=['plan','run','verify','reference','pack','review'])
    cli.add_argument('--archive',type=Path,default=WORK/'M7_review.zip')
    args=cli.parse_args()
    actions=dict(plan=plan,run=run,verify=verify,reference=lambda:verify(WORK.parent/'reference/m7'),
                 pack=pack,review=lambda:review(args.archive))
    actions[args.step]()
