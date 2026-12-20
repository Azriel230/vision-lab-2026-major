"""Recompute validation results from the saved arrays. NumPy only."""
import hashlib
import numpy as np
from work.src.retrieval import unit,rank,macro,diagnostics
from work.src.m2_metrics import CONDITIONS

SEARCH=['random','supervised','contrastive','clip','shift-only']
NAMES={'random':'cnn-random-probe','supervised':'cnn-supervised-probe',
       'contrastive':'cnn-contrastive-probe','clip':'clip-zero-shot',
       'shift-only':'cnn-shift-only-probe','head':'cnn-supervised-head',
       'pixels16':'pixels16','HOG-lite':'HOG-lite'}


def score(f,info,manifest):
    train,val=[[r for r in manifest if r['split']==s] for s in ('train','validation')]
    gallery,ids=[[r['image_id'] for r in a] for a in (train,val)]
    truth={r['image_id']:int(r['class_id']) for r in train}
    y=np.array([int(r['class_id']) for r in val])
    if (len(train)!=120 or len(val)!=40 or set(gallery)&set(ids) or
        {r['source_id'] for r in train}&{r['source_id'] for r in val}):
        raise ValueError('Invalid compact split')
    text=unit(f['clip_text'].reshape(12,-1))[0].reshape(3,4,-1)
    prompt_scores=[macro(y,(unit(f['clip_v0'])[0]@t.T).argmax(1)==y) for t in text]
    if not np.allclose(prompt_scores,info['templates']) or info['prompt']!=int(np.argmax(prompt_scores)):
        raise ValueError('Prompt selection')
    result=[]
    predictions=[]
    queries=[]
    atlas=[]
    controls=[]
    variances={}
    for name,label in NAMES.items():
        encoder='supervised' if name=='head' else name
        cost=info['cost'][encoder]
        ref=f[encoder+'_v0']
        if name in SEARCH:
            g=f[name+'_gallery']
        for i,(t,l) in enumerate(CONDITIONS+[('gray_background',0),('background_only',0)]):
            z=f[encoder+'_v'+str(i)]
            if name=='clip':
                pred=(unit(z)[0]@text[info['prompt']].T).argmax(1)
            elif name=='head':
                pred=f['head_v'+str(i)].argmax(1)
            else:
                pred=f[name+'_pred'+str(i)]
            if pred.shape!=(40,) or not np.isin(pred,[0,1,2,3]).all():
                raise ValueError('Invalid predictions')
            if i==0:
                clean=pred
            if i>=len(CONDITIONS):
                controls.append(dict(method=label,condition=t,changes=int((pred!=clean).sum()),
                                     n=40,ba=macro(y,pred==y) if t=='gray_background' else 'NA',
                                     counts=np.bincount(pred,minlength=4).tolist()))
                continue
            keep=f['keep_v'+str(i)]
            if keep.shape!=(40,) or not ((keep>=0)&(keep<=1)).all():
                raise ValueError('Retention')
            ok=keep>=.9
            run='M4-'+label
            if name in SEARCH:
                top=rank(z,g,ids,gallery)
                prec=np.array([sum(truth[j]==y[k] for j in js)/5 for k,js in enumerate(top)])
                if not i:
                    clean_p=prec
                for k,js in enumerate(top):
                    queries.append(dict(method=name,split='validation',image_id=ids[k],source_id=val[k]['source_id'],
                                   transform=t,level=l,eligible=int(ok[k]),neighbors=' '.join(js),
                                   precision5=prec[k],hit5=int(prec[k]>0),failed=int(not js)))
            for k,r in enumerate(val):
                predictions.append(dict(run_id=run,method=label,seed=17,split='validation',image_id=ids[k],
                                  source_id=r['source_id'],class_id=y[k],transform=t,level=l,y_true=y[k],
                                  y_pred=pred[k],correct=int(pred[k]==y[k]),eligible=int(ok[k])))
            for scope,mask in [('eligible',ok),('full',np.ones(len(ids),bool))]:
                yy=y[mask]
                ba=macro(yy,pred[mask]==yy)
                base=macro(yy,clean[mask]==yy)
                cm=np.zeros((4,4),int)
                np.add.at(cm,(yy,pred[mask]),1)
                picked=[r for k,r in enumerate(val) if mask[k]]
                ns=len({r['source_id'] for r in picked})
                digest=hashlib.sha256('\n'.join(sorted(r['image_id'] for r in picked)).encode()).hexdigest()
                d=diagnostics(ref[mask],z[mask])
                variances[f'{name}/{i}/{scope}']=d.pop('variance')
                rec=dict(name=name,method=label,transform=t,level=l,scope=scope,n=len(yy),
                         n_sources=ns,subset_hash=digest,ba=ba,clean=base,delta_pp=100*(ba-base),
                         matrix=cm.tolist(),**d)
                if name in SEARCH:
                    rec.update(p5=macro(yy,prec[mask]),hit=macro(yy,prec[mask]>0),
                               delta_p5=100*(macro(yy,prec[mask])-macro(yy,clean_p[mask])))
                result.append(rec)
                if scope=='eligible':
                    metrics={'balanced_accuracy':ba,'difference_pp':rec['delta_pp'],
                             's_T':d['s_T'],'cross_cosine':d['cross'],'mean_variance':d['mean_var']}
                    if name in SEARCH:
                        metrics.update(macro_precision_at_5=rec['p5'],hit_at_5=rec['hit'])
                    for metric,value in metrics.items():
                        retrieval=metric in ('macro_precision_at_5','hit_at_5')
                        atlas.append(dict(run_id=run,method=name if retrieval else label,seed=17,
                                    split='validation',subset_hash=digest,transform=t,level=l,metric=metric,
                                    value=value if value is not None else 'NA',n_sources=ns,train_steps=cost['steps'],
                                    train_seconds=cost['seconds'],inference_ms=cost['ms'],
                                    notes=f"n={len(yy)}, eligible, embedding ms, probe fitting separate"))
    return result,predictions,queries,atlas,controls,variances


def examples(queries):
    pool=[r for r in queries if r['method']=='clip' and r['transform']=='clean']
    best=sorted(pool,key=lambda r:(-float(r['precision5']),r['image_id']))[:3]
    worst=sorted([r for r in pool if r not in best],
                 key=lambda r:(float(r['precision5']),r['image_id']))[:3]
    return best+worst
