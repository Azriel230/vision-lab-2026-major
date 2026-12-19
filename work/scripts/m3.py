"""python -m work.scripts.m3 plan | run | verify | pack | review | reference"""
import argparse
import csv
import json
import platform
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from work.scripts.review import WORK, require, verify as verify_m0
from work.scripts.m2 import rows, sha, read
from work.src.m3_metrics import METHODS, summary, tune, errors, subset, project

OUT = WORK/'results/m3'
CFG = WORK/'configs/m3.json'
MAN = WORK/'manifests/manifest.csv'
BEFORE = WORK/'reports/M3_BEFORE.md'
CARD = WORK/'reports/M3_EXPERIMENT_CARD.md'
FILES = ['configs/m3.json','manifests/manifest.csv','manifests/manifest.json',
         'reports/M3_BEFORE.md','reports/M3_EXPERIMENT_CARD.md'] + [
    'results/m3/'+s for s in 'plan.json train.json frozen.json validation.json pairs.csv summary.json matches.png stage.png comparison.png'.split()]


def stamp():
    return datetime.now(timezone.utc).isoformat()


def save(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8',newline='\n')


def select_ids(manifest):
    result = {}
    seen = set()
    for split in ('train','validation'):
        chosen = []
        for c in range(4):
            group = [r for r in manifest if r['split']==split and int(r['class_id'])==c]
            ids = []
            for r in sorted(group,key=lambda r:r['image_id']):
                if r['source_id'] not in seen:
                    ids.append(r['image_id'])
                    seen.add(r['source_id'])
                if len(ids)==2:
                    break
            require(len(ids)==2,'Not enough distinct sources')
            chosen.extend(ids)
        result[split] = chosen
    return result


def plan():
    require(not BEFORE.exists() and not OUT.exists() and not CARD.exists(),'Preserve previous plan')
    verify_m0(lambda p:(WORK/p).read_bytes())
    cfg = read(CFG)
    template = WORK/'reports/M3_TEMPLATE.md'
    original = WORK.parent/'course/templates/EXPERIMENT_CARD.md'
    require(not original.exists() or sha(template)==sha(original),'Template changed')
    lines = template.read_text(encoding='utf8').splitlines()
    lines = lines[:lines.index('**После запуска**')]
    lines[2] += ' M3, Андреев С. В. и Лебедев А. Д., '+stamp()
    answers = [
        'На плоских преобразованиях Pet compact неоднозначные совпадения можно отфильтровать.',
        'Прогноз с помощью ИИ. Мотивация — D. Lowe (2004), раздел 7.1.',
        'NN и ratio + RANSAC. Промежуточный контроль — ratio без RANSAC.',
        'Средняя доля совпадений с ошибкой ≤3 px по H_gt на validation. Единица — пара изображений.',
        'Первые два ID разных источников каждого класса. Контроль H=I. Порог выбираем по средней F1 на train относительно верных NN. При равенстве берём меньший.',
        cfg['forecast'],cfg['revision'],
        '16 train-пар × три порога, затем 16 validation-пар. Один проход, без подстройки.']
    for i,a in zip([i for i,l in enumerate(lines) if l.startswith('- ')],answers,strict=True):
        lines[i]+=' '+a
    OUT.mkdir(parents=True)
    BEFORE.write_text('\n'.join(lines)+'\n',encoding='utf8',newline='\n')
    save(OUT/'plan.json',dict(ids=select_ids(rows(MAN)),manifest=sha(MAN),config=sha(CFG),before=sha(BEFORE)))
    print(read(OUT/'plan.json')['ids'])


def pct(x):
    return 'NA' if x is None else f'{x:.2%}'


def complete(info, records):
    stats = info['stats']['all']
    a,b = stats['NN'],stats['ratio+RANSAC']
    worst = max((r for r in records if r['method']==METHODS[-1]),
                key=lambda r:(r['failure'],r['corner'] or 0))
    desc = worst['status'] if worst['failure'] else f"средняя ошибка углов {worst['corner']:.3f} px"
    after = (WORK/'reports/M3_TEMPLATE.md').read_text(encoding='utf8').split('**После запуска**')[1]
    answers = [
        f"work/configs/m3.json, seed {read(CFG)['seed']}, manifest {sha(MAN)}, {info['start']}, {info['seconds']:.3f} с, τ={info['tau']}.",
        f"NN {pct(a['fraction'])}, ratio + RANSAC {pct(b['fraction'])}. Отказы {a['failures']}/16 и {b['failures']}/16. Два варианта одного кадра зависимы, всего 8 исходников.",
        f"{worst['image_id']} {worst['case']}, ratio + RANSAC — {desc}. При d1=d2=0 неоднозначное соответствие отвергается.",
        'Сходные текстуры дают ложные совпадения. Даже верные соответствия в малой части кадра дают неточную экстраполяцию на углы.',
        'Сравнить при одинаковом числе inliers распределённые и сгруппированные точки по ошибке проекции углов.',
        'План выполнен. Ошибка углов показана как дополнительная диагностика.']
    lines = after.splitlines()
    for i,a in zip([i for i,l in enumerate(lines) if l.startswith('- ')],answers,strict=True):
        lines[i]+=' '+a
    CARD.write_text(BEFORE.read_text(encoding='utf8')+'**После запуска**'+'\n'.join(lines)+'\n',encoding='utf8',newline='\n')


def check_plan(base):
    out = base/'results/m3'
    p = read(out/'plan.json')
    man = base/'manifests/manifest.csv'
    cfg = base/'configs/m3.json'
    require(sha(man)==p['manifest']==read(man.with_suffix('.json'))['manifest_sha256']
            and sha(cfg)==p['config'] and p['ids']==select_ids(rows(man))
            and sha(base/'reports/M3_BEFORE.md')==p['before'],'Inputs changed')
    c = read(cfg)
    require(c['ratios']==[.6,.75,.9] and c['transforms']=={'A':[10,.9,.05],'B':[-20,1.1,.10]},'Protocol')
    return p,c


def csv_rows(data):
    return [{k:'NA' if v is None else str(v) for k,v in r.items()} for r in data]


def run():
    require(not (OUT/'summary.json').exists() and not (OUT/'frozen.json').exists(),'Run already frozen')
    p,c = check_plan(WORK)
    verify_m0(lambda path:(WORK/path).read_bytes())
    from work.src import geometry as geo
    start,t0 = stamp(),time.perf_counter()
    manifest = {r['image_id']:r for r in rows(MAN)}
    def samples(split):
        return [manifest[i] for i in p['ids'][split]]
    train = geo.evaluate(WORK,samples('train'),c)
    save(OUT/'train.json',train)
    lock = tune(train,c['ratios'])
    lock.update(train_sha=sha(OUT/'train.json'),frozen=stamp())
    save(OUT/'frozen.json',lock)
    tau = read(OUT/'frozen.json')['tau']
    val = geo.evaluate(WORK,samples('validation'),c,tau,OUT)
    save(OUT/'validation.json',val)
    records,stats = summary(val,tau)
    geo.chart(records,OUT)
    with (OUT/'pairs.csv').open('w',encoding='utf8',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(csv_rows(records))
    info = dict(stats=stats,tau=tau,start=start,seconds=time.perf_counter()-t0,
                system=platform.platform(),python=platform.python_version(),
                opencv=geo.cv2.__version__,numpy=geo.np.__version__)
    complete(info,records)
    info['hashes'] = {k:sha(WORK/k) for k in FILES if not k.endswith('summary.json')}
    save(OUT/'summary.json',info)
    verify(WORK)


def verify(base=WORK):
    import math
    out = base/'results/m3'
    p,c = check_plan(base)
    info = read(out/'summary.json')
    require(info['hashes']=={k:sha(base/k) for k in FILES if not k.endswith('summary.json')},'SHA mismatch')
    train,val = [read(out/(s+'.json')) for s in ('train','validation')]
    lock = read(out/'frozen.json')
    best = tune(train,c['ratios'])
    require(lock['train_sha']==sha(out/'train.json') and lock['tau']==best['tau']==info['tau']
            and best['grid']==lock['grid'],'Invalid selection')
    for split,pairs in [('train',train),('validation',val)]:
        expected = [(i,k) for i in p['ids'][split] for k in ('A','B')]
        require([(r['id'],r['case']) for r in pairs]==expected,'Coverage')
        for r in pairs:
            w,h = r['size']
            require(max(w,h)==256 and r['split']==split,'Size or split')
            angle,scale,dx = c['transforms'][r['case']]
            a,b = scale*math.cos(math.radians(angle)),scale*math.sin(math.radians(angle))
            x,y = (w-1)/2,(h-1)/2
            for u,v in [(0,0),(w-1,0),(0,h-1),(w-1,h-1)]:
                q = (x+w*dx+a*(u-x)+b*(v-y),y-b*(u-x)+a*(v-y))
                require(math.dist(project(r['gt'],[u,v]),q)<1e-7,'GT mismatch')
            n,k = r['keypoints']
            require(len(r['matches'])==(n if k else 0),'Missing NN')
            for m in r['matches']:
                require(m['d1']>=0 and ((k==1 and m['d2'] is None) or
                        (k>=2 and m['d2']>=m['d1'])),'Distances')
            if split=='validation':
                for method in METHODS:
                    fit = r['fits'][method]
                    require((fit['H'] is None)==(fit['status']!='ok'),'Failure flag')
                    require(fit['H'] is None or len(subset(r,method,lock['tau']))>=4,'Underdetermined H')
    records,stats = summary(val,lock['tau'])
    # Small platform-dependent rounding differences are acceptable.
    for row,ref in zip(rows(out/'pairs.csv'),csv_rows(records),strict=True):
        for k,v in ref.items():
            require(row[k]==v or (k in ('fraction','error','corner') and
                    math.isclose(float(row[k]),float(v),abs_tol=1e-9)),'Pair metric mismatch')
    for case,methods in stats.items():
        for method,metrics in methods.items():
            for k,v in metrics.items():
                actual = info['stats'][case][method][k]
                require(actual==v or (v is not None and math.isclose(actual,v,abs_tol=1e-9)),'Summary mismatch')
    print('M3 OK · 16 train + 16 validation · 48 строк · τ =',lock['tau'])
    return info


def review(path):
    with ZipFile(path) as z,tempfile.TemporaryDirectory() as tmp:
        require(sorted(z.namelist())==sorted(FILES),'Archive contents')
        for k in FILES:
            f = Path(tmp)/k
            f.parent.mkdir(parents=True,exist_ok=True)
            f.write_bytes(z.read(k))
        return verify(Path(tmp))


def pack():
    verify()
    path = WORK/'M3_review.zip'
    with ZipFile(path,'w',ZIP_DEFLATED) as z:
        for k in FILES:
            z.write(WORK/k,k)
    review(path)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('step',choices=['plan','run','verify','pack','reference','review'])
    cli.add_argument('--archive',type=Path,default=WORK/'M3_review.zip')
    args = cli.parse_args()
    actions = dict(plan=plan,run=run,verify=verify,pack=pack,
                   reference=lambda:verify(WORK.parent/'reference/m3'),
                   review=lambda:review(args.archive))
    actions[args.step]()
