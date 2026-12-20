"""M8: DDPM and spectral controls."""
import argparse
import csv
import platform
import tempfile
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np
from work.scripts.m3 import WORK,stamp,require,sha,read,rows
from work.scripts.m4 import fill,save

OUT=WORK/'results/m8'
CFG=WORK/'configs/m8.json'
BEFORE=WORK/'reports/M8_BEFORE.md'
CARD=WORK/'reports/M8_EXPERIMENT_CARD.md'
TEMPLATE=WORK/'reports/M8_TEMPLATE.md'
from work.scripts.m3 import verify_m0
from work.scripts.m7 import groups, verify as verify_gan
from work.scripts.m6 import compare
from work.src.diffusion import sample,schedule
from work.src.m8_eval import analyze,summary
from starter.protocol import stable_seed,eight_gaussians
MAN=WORK/'manifests/manifest.csv'
FILES=['configs/m8.json','reports/M8_BEFORE.md','reports/M8_EXPERIMENT_CARD.md',
       'manifests/manifest.csv','manifests/manifest.json']+['results/m8/'+n for n in
       'plan.json run.json arrays.npz summary.json images.csv diagnostic.png trajectories.png coverage.png spectra.png tones.png'.split()]
INDEX='results/m8/hashes.json'


def selected(man):
    train,_=groups(man)
    return [r for i,r in enumerate(train) if i%30<2]


def plan():
    require(not OUT.exists() and not BEFORE.exists() and not CARD.exists(),'Plan exists')
    verify_m0(lambda p:(WORK/p).read_bytes())
    original=WORK.parent/'course/templates/EXPERIMENT_CARD.md'
    require(not original.exists() or sha(original)==sha(TEMPLATE),'Course template changed')
    c=read(CFG)
    source='work' if (WORK/'results/m7/hashes.json').exists() else 'reference/m7'
    base=WORK.parent/source
    verify_gan(base)
    body=TEMPLATE.read_text(encoding='utf8').split('**После запуска**')[0]
    text=fill(body.replace('дата:', 'дата: M8, Андреев С. В. и Лебедев А. Д., '+stamp()),[
        'На смеси M7 проверяем покрытие DDPM. На Pet различаем подавление частот и снижение SNR.',
        'Ho и соавторы, R12, алгоритмы 1 и 2. Прогноз составлен с ИИ.',
        'DDPM против GAN из '+source+'. В отдельном опыте сравниваем оригинал, blur и независимый белый шум.',
        '1000 генераций, число мод и доля вне. Средняя мощность в полосе 0,30–0,50 цикла/пиксель на фото train.',
        'Seed 17, те же центры и пороги M7, первые два ID по алфавиту на породу. Контроли — oracle и две синусоиды.',
        c['forecast'],c['revision'],
        '1000 обновлений по 128, последний шаг обучения, 100 обратных переходов. Восемь фото по 20 повторов шума.'])
    OUT.mkdir(parents=True)
    BEFORE.write_text(text,encoding='utf8',newline='\n')
    save(OUT/'plan.json',dict(config=sha(CFG),before=sha(BEFORE),manifest=sha(MAN),
         source=source,gan=sha(base/'results/m7/arrays.npz'),ids=[r['image_id'] for r in selected(MAN)]))
    print('M8 plan saved · GAN',source)


def check(base):
    man=base/'manifests/manifest.csv'
    cfg=base/'configs/m8.json'
    c=read(cfg)
    p=read(base/'results/m8/plan.json')
    require(p['config']==sha(cfg) and p['before']==sha(base/'reports/M8_BEFORE.md')
            and p['manifest']==sha(man)==read(man.with_suffix('.json'))['manifest_sha256']
            and p['ids']==[r['image_id'] for r in selected(man)] and p['source'] in ('work','reference/m7'),'Plan changed')
    require([c[k] for k in ('seed','T','beta_start','beta_end','steps','batch','lr','blur','noise','repeats')]
            ==[17,100,.0001,.1,1000,128,.001,1,.08,20],'Protocol')
    return c,p


def complete(s,info):
    after=TEMPLATE.read_text(encoding='utf8').split('**После запуска**')[1]
    body=fill(after.strip(),[
        f"work/configs/m8.json, seed 17, {info['start']}. SHA-256 manifest {sha(MAN)}.",
        f"DDPM покрыл {s['ddpm']['covered']}/8, вне мод {s['ddpm']['outside']:.1%}. Прирост мощности от шума {s['gain']:.6f}. Один seed, малая выборка фото.",
        f"У GAN вне мод {s['gan']['outside']:.1%}, у реального контроля {s['real']['outside']:.1%}. Само покрытие не гарантирует совпадения плотностей.",
        'Разброс связан как с ошибкой предсказания шума, так и с приближением конечного распределения стандартной нормалью.',
        'При фиксированных весах сравнить старт из N(0,I) и из прямого процесса на независимых реальных точках при T=100.',
        'Бюджет соблюдён. Дополнительно измерена ошибка восстановления x0 по уровням шума.'])
    CARD.write_text(BEFORE.read_text(encoding='utf8')+'\n**После запуска**\n\n'+body,encoding='utf8',newline='\n')


def records(man,c):
    for r in selected(man):
        yield dict(image_id=r['image_id'],source_id=r['source_id'],split=r['split'],
                   transform='L-64-bilinear / blur-1-reflect / noise-0.08-x20',
                   seed=str(stable_seed(r['image_id'],'M8',c['noise'],c['seed'])))


def run():
    from work.src.m8_train import fit
    from work.src.m8_plots import draw
    from PIL import Image
    import time,torch,scipy
    require(not CARD.exists() and not (WORK/INDEX).exists(),'M8 finished. Use verify.')
    c,p=check(WORK)
    source=WORK.parent/p['source']/'results/m7/arrays.npz'
    require(sha(source)==p['gan'],'GAN results changed')
    with np.load(source,allow_pickle=False) as g:
        a=dict(gan=g['fake'],real=g['real'],initial=g['noise'].astype(float))
    images=[]
    for r in selected(MAN):
        path=WORK/'data/oxford-iiit-pet'/r['image_path']
        require(sha(path)==r['image_sha256'],r['image_id'])
        with Image.open(path) as im:
            images.append(np.asarray(im.convert('L').resize((64,64),Image.Resampling.BILINEAR),float)/255)
    a['images']=np.stack(images)
    a.update(analyze(a['images'],p['ids'],c))
    start=stamp()
    t=time.perf_counter()
    a.update(fit(c))
    train=time.perf_counter()-t
    t=time.perf_counter()
    a['path']=sample(schedule(c),a,a['initial'],22)
    info=dict(start=start,train_seconds=train,sampling_seconds=time.perf_counter()-t,
              system=platform.platform(),torch=str(torch.__version__),scipy=scipy.__version__,
              python=platform.python_version(),numpy=np.__version__,device='CPU')
    np.savez_compressed(OUT/'arrays.npz',**a)
    s=summary(a,c)
    save(OUT/'summary.json',s)
    save(OUT/'run.json',info)
    lines=list(records(MAN,c))
    with (OUT/'images.csv').open('w',encoding='utf8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(lines[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(lines)
    draw(OUT,a,s,c,p)
    complete(s,info)
    save(WORK/INDEX,{k:sha(WORK/k) for k in FILES})
    verify()


def verify(base=WORK):
    require(read(base/INDEX)=={k:sha(base/k) for k in FILES},'Artifact hash mismatch')
    c,p=check(base)
    out=base/'results/m8'
    with np.load(out/'arrays.npz',allow_pickle=False) as data:
        a=dict(data)
    require(all(np.isfinite(v).all() for v in a.values()),'Nonfinite values')
    require(a['images'].shape==(8,64,64) and a['path'].shape==(101,1000,2)
            and a['loss'].shape==(1000,),'Wrong dimensions')
    require(np.array_equal(a['real'],eight_gaussians(1000,18)[0]),'Real sample')
    require(rows(out/'images.csv')==list(records(base/'manifests/manifest.csv',c)),'IDs')
    for k,v in analyze(a['images'],p['ids'],c).items():
        require(np.allclose(a[k],v,atol=1e-9),k)
    require(np.allclose(sample(schedule(c),a,a['initial'],22),a['path'],atol=1e-7),'Sampler replay')
    s=read(out/'summary.json')
    require(compare(summary(a,c),s),'Recomputed results mismatch')
    print('M8 OK · 1000 updates · 100 reverse steps · 8 × 20 spectra')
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
    path=WORK/'M8_review.zip'
    with ZipFile(path,'w',ZIP_DEFLATED) as z:
        for key in FILES+[INDEX]:
            z.write(WORK/key,key)
    review(path)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('step',choices=['plan','run','verify','reference','pack','review'])
    cli.add_argument('--archive',type=Path,default=WORK/'M8_review.zip')
    args=cli.parse_args()
    actions=dict(plan=plan,run=run,verify=verify,reference=lambda:verify(WORK.parent/'reference/m8'),
                 pack=pack,review=lambda:review(args.archive))
    actions[args.step]()
