"""M9. Keep validation and the single reviewed test measurement separate."""
import argparse
import hashlib
import json
import tempfile
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED,ZipInfo
import numpy as np
from work.scripts.m3 import WORK,verify_m0,stamp,sha,read,rows
from work.scripts.m4 import save
from work.scripts.m6 import compare
from work.scripts.m1 import table
from work.src.m9_stats import score,require,SEEDS,MODES,reconstruct
from work.src.m9_atlas import subset,atlas

ROOT=WORK.parent
CFG=WORK/'configs/m9.json'
MAN=WORK/'manifests/manifest.csv'
OUT=WORK/'results/m9'
REPORT=WORK/'reports'
PRE=REPORT/'PREREGISTRATION.md'
REVIEW=REPORT/'M9_REVIEW.json'
LOCK=OUT/'frozen.json'
FILES='run.json order.json predictions.csv features.npz atlas.npz ms.json summary.json detail.json atlas.json atlas.csv intervals.png curves.png errors.png atlas.png'.split()
COMMON='configs/m9.json manifests/manifest.csv manifests/manifest.json'.split()
FIELDS=['reviewer','date','question','strength','risk','change','author_response','protocol_sha256']


def manifest(base,split):
    man=base/'manifests/manifest.csv'
    require(sha(man)==read(man.with_suffix('.json'))['manifest_sha256'],'Manifest hash')
    rr=rows(man)
    require(len(rr)==len({r['image_id'] for r in rr})==240,'Expected M0 compact')
    require(len({r['image_sha256'] for r in rr})==240,'Duplicate')
    sources={}
    for r in rr:
        pair=r['split'],r['class_id']
        require(sources.setdefault(r['source_id'],pair)==pair,'Group leakage')
    train=[r for r in rr if r['split']=='train']
    items=sorted([r for r in rr if r['split']==split],key=lambda r:r['image_id'])
    for data,n in [(train,30),(items,10 if split=='validation' else 20)]:
        require(all(sum(int(r['class_id'])==k for r in data)==n for k in range(4)),'Wrong counts')
    require(len(train)==120 and len(items)==(40 if split=='validation' else 80),'Invalid split size')
    return train,items


def config():
    c=read(CFG)
    require([c[k] for k in ('seeds','batch_size','lr','epochs','max_shift_percent','levels',
        'retention','target_pp','clean_floor_pp','bootstrap','bootstrap_seed','seconds_limit','prompt')]
        ==[[17,29,43],32,.001,10,5,[0,5,10],.9,5,-3,2000,2026,1200,1],'Protocol mismatch')
    require(c['atlas_C']==dict(random=1,contrastive=1,pixels16=10,**{'HOG-lite':1}),'Frozen probes')
    return c


def bundle(path):
    files=[CFG,MAN,MAN.with_suffix('.json'),WORK/'configs/m9_encoder.npz',REPORT/'M9_PROTOCOL.md',
           WORK/'requirements-m4.txt',ROOT/'starter/requirements.txt',ROOT/'starter/requirements-base.txt']
    for folder in [WORK/'src',WORK/'scripts',WORK/'tests',ROOT/'starter']:
        files.extend(folder.glob('*.py'))
    with ZipFile(path,'w') as z:
        for f in sorted(files,key=lambda x:x.relative_to(ROOT).as_posix()):
            z.writestr(ZipInfo(f.relative_to(ROOT).as_posix()),f.read_bytes())


def plan():
    require(not PRE.exists() and not LOCK.exists() and not (OUT/'test').exists(),'Existing plan or test')
    config()
    verify_m0(lambda p:(WORK/p).read_bytes())
    val=WORK if (OUT/'validation/hashes.json').exists() else ROOT/'reference/m9'
    s=verify(val,'validation')
    require(sha(val/'manifests/manifest.csv')==sha(MAN) and sha(val/'configs/m9.json')==sha(CFG),
            'Run validation on your own manifest first')
    OUT.mkdir(parents=True,exist_ok=True)
    bundle(OUT/'protocol.zip')
    text=(REPORT/'M9_PROTOCOL.md').read_text(encoding='utf8')
    text+=f"\n\nДата UTC {stamp()}  \nSHA-256 protocol.zip {sha(OUT/'protocol.zip')}  \nSHA-256 manifest {sha(MAN)}  \nИсточники validation по классам {s['main']['sources']}.\n"
    PRE.write_text(text,encoding='utf8',newline='\n')
    save(OUT/'plan.json',dict(protocol=sha(PRE),archive=sha(OUT/'protocol.zip'),date=stamp()))
    print('Send PREREGISTRATION.md and protocol.zip for review. SHA-256',sha(PRE))


def check_review(r,h):
    require(all(isinstance(r.get(k),str) and r[k].strip() not in ('','-','TODO','...') for k in FIELDS),'Incomplete review')
    require(r['protocol_sha256']==h,'Review for a different plan')
    require(datetime.fromisoformat(r['date']).date()<=datetime.fromisoformat(stamp()).date(),'Future review')


def review_input():
    require(PRE.exists() and not LOCK.exists() and not REVIEW.exists(),'Need plan and no previous review')
    r={k:input(k+' > ').strip() for k in FIELDS[:-1]}
    r['protocol_sha256']=sha(PRE)
    check_review(r,sha(PRE))
    save(REVIEW,r)


def guard():
    p=read(OUT/'plan.json')
    require(p['protocol']==sha(PRE) and p['archive']==sha(OUT/'protocol.zip'),'Plan changed')
    with tempfile.TemporaryDirectory() as tmp:
        new=Path(tmp)/'new.zip'
        bundle(new)
        require(sha(new)==p['archive'],'Code or inputs changed after plan')
    r=read(REVIEW)
    check_review(r,p['protocol'])
    require(r['date'][:10]>=p['date'][:10],'Review before plan')
    return dict(plan=sha(OUT/'plan.json'),review=sha(REVIEW),protocol=sha(PRE))


def freeze():
    require(not LOCK.exists() and not (OUT/'test').exists(),'Already frozen')
    values=guard()
    save(LOCK,dict(**values,utc=stamp()))
    print('Frozen',sha(LOCK))


def check_lock():
    require(LOCK.exists(),'Need real peer review and freeze before test')
    lock=read(LOCK)
    require(lock==dict(**guard(),utc=lock['utc']),'Review changed')


def scope_files(split):
    files=COMMON+[f'results/m9/{split}/'+k for k in FILES]
    if split=='test':
        files+=['reports/PREREGISTRATION.md','reports/M9_REVIEW.json','results/m9/frozen.json',
                'results/m9/plan.json','results/m9/protocol.zip','results/m9/opened.json']
    return files


def calculate(base,split):
    tr,items=manifest(base,split)
    out=base/'results/m9'/split
    records=rows(out/'predictions.csv')
    with np.load(out/'features.npz',allow_pickle=False) as f:
        s,d=score(records,items,f['features'])
        images=f['images']
    with np.load(out/'atlas.npz',allow_pickle=False) as f:
        arrays=dict(f)
    q=subset(items)
    at=atlas(arrays,tr,q)
    ms=read(out/'ms.json')
    info=read(out/'run.json')
    require(info['split']==split and len(info['runs'])==6,'Runs')
    for i,seed in enumerate(SEEDS):
        pair=info['runs'][2*i:2*i+2]
        require([r['method'] for r in pair]==list(MODES) and pair[0]['initial']==pair[1]['initial'],'Unpaired init')
        require(all(r['seed']==seed and r['steps']==len(r['losses'])==40 and r['params']==6164 for r in pair),'Budget')
        perm=np.random.default_rng(seed)
        aug=np.random.default_rng(np.random.SeedSequence([seed,1]))
        order=read(out/'order.json')[str(seed)]
        require(len(order)==10,'Epochs')
        for e in order:
            require(e['ids']==[tr[k]['image_id'] for k in perm.permutation(120)]
                    and np.allclose(e['aug'],aug.uniform(-5,5,120)),'Training schedule')
    pred,_,ok,y,ids=reconstruct(records,items)
    def digest(names):
        return hashlib.sha256('\n'.join(sorted(names)).encode()).hexdigest()
    def row(name,seed,subset_hash,t,l,metric,value,n,steps,seconds,ms,note):
        return dict(run_id=f'M9-{name}-{seed}',method=name,seed=seed,split=split,subset_hash=subset_hash,
            transform=t,level=l,metric=metric,value='NA' if value is None else format(value,'.9g'),n_sources=n,
            train_steps=steps,train_seconds=seconds,inference_ms=ms,notes=note)
    tab=[]
    for v in d:
        mask=ok if v['scope']=='main' else np.ones(len(y),bool)
        run=next(r for r in info['runs'] if r['seed']==v['seed'] and r['method']==v['method'])
        h=digest([r['image_id'] for r,k in zip(items,mask) if k])
        for key,value in [('balanced_accuracy',v['ba']/100),('difference_pp',v['delta']),('s_T',v['s_T']),('mean_variance',v['mean_var'])]:
            tab.append(row(v['method'],v['seed'],h,'shift' if v['level'] else 'clean',v['level'],key,value,
                len(set(ids[mask])),40,run['seconds'],run['ms'],v['scope']+' n='+str(v['n'])))
    from work.src.m9_atlas import VIEWS
    for v in at:
        k=v['method']
        keep=arrays['keep_v'+str(VIEWS.index((v['transform'],v['level'])))]
        h=digest([r['image_id'] for i,r in enumerate(q) if keep[i]>=.9 or v['scope']=='full'])
        steps=40 if k in ('supervised','contrastive') else 0
        seconds=info['runs'][0]['seconds'] if k=='supervised' else (1.423649606999959 if k=='contrastive' else 0)
        for key in ('ba','delta','s_T','cross','mean_var','p5','hit5','changes'):
            tab.append(row(k,17,h,v['transform'],v['level'],key,v[key],v['sources'],steps,seconds,ms[k],
                v['scope']+' n='+str(v['n'])+' encoder only, contrastive time from M4 reference'))
    return s,d,at,tab,items,records,images


def finish(split):
    from work.src.m9_plots import draw
    out=OUT/split
    s,d,at,tab,items,records,images=calculate(WORK,split)
    for name,obj in [('summary',s),('detail',d),('atlas',at)]:
        save(out/(name+'.json'),obj)
    table(out/'atlas.csv',tab)
    draw(out,s,d,at,items,records,images)
    save(out/'hashes.json',{k:sha(WORK/k) for k in scope_files(split)})
    verify(WORK,split)


def run(split,folder=None):
    if split=='test':
        check_lock()
        require(not (OUT/'opened.json').exists(),'Test already opened')
    else:
        require(not PRE.exists(),'No more exploration after plan')
    from threadpoolctl import threadpool_limits
    from work.src.m9_train import load,training,evaluate
    from work.src.m9_atlas import extract,prepare_clip
    from importlib.metadata import version
    import transformers
    c=config()
    verify_m0(lambda p:(WORK/p).read_bytes())
    tr,items=manifest(WORK,split)
    out=OUT/split
    require(not out.exists(),'Existing output. Use verify')
    prepared=prepare_clip(c,folder)
    train=load(WORK,tr)
    out.mkdir(parents=True)
    start=stamp()
    with threadpool_limits(limits=2):
        models,order,info=training(train,c,WORK/'checkpoints/m9'/split)
        info.update(start=start,split=split,versions={p:version(p) for p in ('transformers','pillow','scikit-learn','matplotlib')})
        save(out/'run.json',info)
        save(out/'order.json',order)
        if split=='test':
            check_lock()
            with (OUT/'opened.json').open('x') as stream:
                json.dump(dict(utc=stamp(),lock=sha(LOCK)),stream)
        data=load(WORK,items)
        records,f,img=evaluate(models,data)
        table(out/'predictions.csv',records)
        np.savez_compressed(out/'features.npz',features=f,images=img,**{'cnn_'+k:v.numpy() for k,v in models['17-plain'].state_dict().items()})
        z,ms=extract(WORK,train,load(WORK,subset(items)),models['17-plain'],c,folder,prepared)
        np.savez_compressed(out/'atlas.npz',**z)
        save(out/'ms.json',ms)
    finish(split)


def verify(base,split):
    out=base/'results/m9'/split
    require(read(out/'hashes.json')=={k:sha(base/k) for k in scope_files(split)},'Artifact digest')
    if split=='test':
        root=out.parent
        lock=read(root/'frozen.json')
        p=read(root/'plan.json')
        check_review(read(base/'reports/M9_REVIEW.json'),p['protocol'])
        require(lock['review']==sha(base/'reports/M9_REVIEW.json') and lock['plan']==sha(root/'plan.json')
                and p['protocol']==sha(base/'reports/PREREGISTRATION.md')==lock['protocol']
                and p['archive']==sha(root/'protocol.zip') and read(root/'opened.json')['lock']==sha(root/'frozen.json')
                and p['date']<=lock['utc']<=read(root/'opened.json')['utc'],'Registration chronology')
    s,d,at,tab,*_=calculate(base,split)
    for name,obj in [('summary',s),('detail',d),('atlas',at)]:
        require(compare(obj,read(out/(name+'.json'))),'Recompute '+name)
    saved=rows(out/'atlas.csv')
    require(len(saved)==len(tab),'Atlas size')
    for x,y in zip(saved,tab):
        for k,v in y.items():
            if x[k]!=str(v):
                require(k=='value' and np.isclose(float(x[k]),float(v),atol=1e-8),'Atlas mismatch')
    print('M9 OK',split,'·',s['main']['n'],'photos ·',sum(s['main']['sources']),'sources')
    return s


def review(path):
    with ZipFile(path) as z,tempfile.TemporaryDirectory() as tmp:
        names=z.namelist()
        split='test' if 'results/m9/frozen.json' in names else 'validation'
        require(sorted(names)==sorted(scope_files(split)+[f'results/m9/{split}/hashes.json']),'Archive contents')
        for name in names:
            dest=Path(tmp)/name
            dest.parent.mkdir(exist_ok=True,parents=True)
            dest.write_bytes(z.read(name))
        return verify(Path(tmp),split)


def pack(split):
    verify(WORK,split)
    path=WORK/'M9_review.zip'
    with ZipFile(path,'w',ZIP_DEFLATED) as z:
        for key in scope_files(split)+[f'results/m9/{split}/hashes.json']:
            z.write(WORK/key,key)
    review(path)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('step',choices='pilot plan peer freeze run verify reference pack review'.split())
    cli.add_argument('--archive',type=Path,default=WORK/'M9_review.zip')
    cli.add_argument('--clip-folder',type=Path)
    args=cli.parse_args()
    split='test' if (OUT/'test').exists() else 'validation'
    actions=dict(pilot=lambda:run('validation',args.clip_folder),plan=plan,peer=review_input,freeze=freeze,
                 run=lambda:run('test',args.clip_folder),verify=lambda:verify(WORK,split),
                 reference=lambda:verify(ROOT/'reference/m9','validation'),pack=lambda:pack(split),
                 review=lambda:review(args.archive))
    actions[args.step]()

