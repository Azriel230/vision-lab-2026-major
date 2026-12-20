"""M6: small synthetic experiments without Pet, GPU or model downloads."""
import argparse
import csv
import platform
import tempfile
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np
from work.scripts.m3 import WORK,stamp,require,sha,read,rows
from work.scripts.m4 import fill,save

OUT=WORK/'results/m6'
CFG=WORK/'configs/m6.json'
BEFORE=WORK/'reports/M6_BEFORE.md'
CARD=WORK/'reports/M6_EXPERIMENT_CARD.md'
TEMPLATE=WORK/'reports/M6_TEMPLATE.md'
FILES=['configs/m6.json','reports/M6_BEFORE.md','reports/M6_EXPERIMENT_CARD.md']+[
    'results/m6/'+name for name in
    'plan.json run.json summary.json checks.csv inputs.npz attention.png windows.png stft.png distillation.png'.split()]
INDEX='results/m6/hashes.json'


def plan():
    require(not OUT.exists() and not BEFORE.exists() and not CARD.exists(),'Plan exists')
    original=WORK.parent/'course/templates/EXPERIMENT_CARD.md'
    require(not original.exists() or sha(original)==sha(TEMPLATE),'Course template changed')
    c=read(CFG)
    body=TEMPLATE.read_text(encoding='utf8').split('**После запуска**')[0]
    text=fill(body.replace('дата:', 'дата: M6, Андреев С. В. и Лебедев А. Д., '+stamp()),[
        'Без координат self-attention переставляет выходы вслед за входами. При переносе только содержания позиции меняют смысл токенов.',
        'Vaswani et al. (2017), §3.2 и §3.5. Dosovitskiy et al. (2021), §3.1. Численный прогноз подготовлен с ИИ.',
        'Перестановка всего токена с позицией против перестановки содержимого при неподвижных позициях.',
        'Максимальная абсолютная разность выходов до pooling и после среднего. Единица — синтетическое изображение. Split Pet не используется.',
        'Одни веса, float32, одна перестановка на все режимы. Без dropout и маски. Контроли — без позиций и однотонное поле.',
        c['forecast'],c['revision'],
        'Четыре входа, три режима, один seed, без обучения. Три звуковых сигнала и две основные температуры.'])
    OUT.mkdir(parents=True)
    BEFORE.write_text(text,encoding='utf8',newline='\n')
    save(OUT/'plan.json',dict(config=sha(CFG),before=sha(BEFORE)))
    print('M6 plan saved')


def check(base):
    p=read(base/'results/m6/plan.json')
    config=base/'configs/m6.json'
    require(p==dict(config=sha(config),before=sha(base/'reports/M6_BEFORE.md')),'Changed inputs')
    c=read(config)
    require(len(c['teacher'])==len(c['student'])==4 and c['atol']==1e-6 and c['rtol']==1e-5,'Protocol')
    return c


def complete(s,c,info):
    after=TEMPLATE.read_text(encoding='utf8').split('**После запуска**')[1]
    normal=[r['token_error'] for r in s['checks'] if r['mode']!='content-only']
    moved=[r['token_error'] for r in s['checks'] if r['mode']=='content-only' and r['image']!='constant']
    body=fill(after.strip(),[
        f"work/configs/m6.json, seed {c['seed']}, {info['start']}. Вместо manifest Pet используем SHA-256 синтетических входов {info['inputs']}.",
        f"Максимум двух контролей {max(normal):.3e}. При переносе только содержания у трёх разных входов от {min(moved):.5f} до {max(moved):.5f}. Выборка демонстрационная, один seed.",
        'На константе перестановка содержания оставляет исходный вход и среднее неизменными, хотя эталонный переставленный выход с позициями может отличаться.',
        'Фиксированная координата меняет взаимодействие патчей. При одинаковых патчах меняется только выбранный эталон сравнения.',
        'Умножать позиционную часть на 0, 0,1 и 1 при одинаковых данных и весах. Отдельно проверять токены и среднее.',
        'Основной протокол выполнен. Дополнительно проверены карты внимания и однородность по масштабу.'])
    CARD.write_text(BEFORE.read_text(encoding='utf8')+'\n**После запуска**\n\n'+body,encoding='utf8',newline='\n')


def run():
    from work.src.m6_experiment import inputs,evaluate
    from work.src.m6_plots import draw
    require(not CARD.exists() and not (WORK/INDEX).exists(),'M6 finished. Use verify.')
    c=check(WORK)
    start=stamp()
    data=inputs(c['seed'])
    np.savez_compressed(OUT/'inputs.npz',**data)
    info=dict(start=start,inputs=sha(OUT/'inputs.npz'),system=platform.platform(),
              python=platform.python_version(),numpy=np.__version__,device='CPU')
    s,v,spectra=evaluate(data,c)
    save(OUT/'summary.json',s)
    save(OUT/'run.json',info)
    with (OUT/'checks.csv').open('w',encoding='utf8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(s['checks'][0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(s['checks'])
    draw(OUT,data,s,v,spectra)
    complete(s,c,info)
    save(WORK/INDEX,{k:sha(WORK/k) for k in FILES})
    verify()


def compare(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(compare(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(compare(x,y) for x,y in zip(a,b))
    if isinstance(a,float):
        return bool(np.isclose(a,b,atol=1e-6,rtol=1e-5))
    return a==b


def verify(base=WORK):
    from work.src.m6_experiment import evaluate
    require(read(base/INDEX)=={k:sha(base/k) for k in FILES},'Artifact hash mismatch')
    c=check(base)
    out=base/'results/m6'
    require(read(out/'run.json')['inputs']==sha(out/'inputs.npz'),'Inputs mismatch')
    with np.load(out/'inputs.npz',allow_pickle=False) as data:
        raw=dict(data)
        require(raw['images'].shape==(4,3,64,64) and raw['images'].dtype==np.float32,'Image shape')
        calc,_,_=evaluate(raw,c)
    saved=read(out/'summary.json')
    require(compare(calc,saved),'Recomputed results mismatch')
    require(rows(out/'checks.csv')==[{k:str(v) for k,v in row.items()} for row in saved['checks']],'CSV mismatch')
    for r in calc['checks']:
        if r['mode']!='content-only':
            require(r['equivariant'] and r['invariant'] and r['map_ok'],'Permutation test failed')
    require([a['peak_hz'] for a in calc['audio']]==[440,440,880],'STFT peaks')
    print('M6 OK · 12 checks · 3 STFT · 2 temperatures')
    return saved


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
    path=WORK/'M6_review.zip'
    with ZipFile(path,'w',ZIP_DEFLATED) as z:
        for key in FILES+[INDEX]:
            z.write(WORK/key,key)
    review(path)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('step',choices=['plan','run','verify','reference','pack','review'])
    cli.add_argument('--archive',type=Path,default=WORK/'M6_review.zip')
    args=cli.parse_args()
    actions=dict(plan=plan,run=run,verify=verify,reference=lambda:verify(WORK.parent/'reference/m6'),
                 pack=pack,review=lambda:review(args.archive))
    actions[args.step]()
