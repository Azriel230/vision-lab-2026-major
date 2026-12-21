"""Paired estimates in percentage points, with source-level resampling."""
import numpy as np
from work.src.retrieval import diagnostics

SEEDS=(17,29,43)
LEVELS=(0,5,10)
MODES=('plain','shift')


def require(cond,msg):
    if not cond:
        raise ValueError(msg)


def counts(y,ids):
    return [len(set(ids[y==k])) for k in range(4)]


def macro(x,y):
    return np.mean([x[y==k].mean(axis=0) for k in range(4)],axis=0)


def paired(diff,y,ids):
    """N x 2 matrix (clean, shifted). Draw the same clusters in both columns."""
    y,ids,diff=map(np.asarray,(y,ids,diff))
    require(diff.shape==(len(y),2) and len(ids)==len(y) and np.isfinite(diff).all(),'Shape')
    require(np.isin(y,range(4)).all(),'Class')
    require(all(len(set(y[ids==i]))==1 for i in set(ids)),'Mixed class cluster')
    if min(counts(y,ids))<2:
        return None
    rng=np.random.default_rng(2026)
    means=[]
    for k in range(4):
        groups=sorted(set(ids[y==k]))
        sums=np.array([diff[ids==i].sum(0) for i in groups])
        sizes=np.array([(ids==i).sum() for i in groups])
        draw=rng.integers(len(groups),size=(2000,len(groups)))
        means.append(sums[draw].sum(1)/sizes[draw].sum(1)[:,None])
    return np.percentile(np.mean(means,axis=0),[2.5,97.5],axis=0).T.tolist()


def decision(ci):
    if ci is None:
        return 'Недостаточно данных'
    clean,shift=ci
    if clean[0]>=-3 and shift[0]>=5:
        return 'Данные поддерживают гипотезу'
    if clean[1]<-3 or shift[1]<5:
        return 'Данные противоречат гипотезе'
    return 'Точности опыта недостаточно'


def aggregate(correct,y,ids):
    # N x seed x method x level. Keep the two endpoints of interest paired.
    n=counts(y,ids)
    result=dict(n=len(y),sources=n)
    if min(n)==0:
        return dict(**result,ci=None,verdict=decision(None))
    ba=100*macro(correct,y)
    d=100*(correct[:,:,1,:]-correct[:,:,0,:])
    delta=np.stack([d[:,:,0],d[:,:,1:].mean(-1)],axis=-1)
    seed=macro(delta,y)
    ci=paired(delta.mean(1),y,ids)
    return dict(**result,ba=ba.tolist(),seed=seed.tolist(),effect=seed.mean(0).tolist(),
                ranges=[seed.min(0).tolist(),seed.max(0).tolist()],
                signs=np.sign(seed).astype(int).tolist(),ci=ci,verdict=decision(ci))


def reconstruct(records,items):
    n=len(items)
    order={r['image_id']:i for i,r in enumerate(items)}
    require(n==len(order) and len(records)==n*18,'Missing predictions')
    pred=np.full((n,3,2,3),-1,int)
    keep=np.full((n,3),-1.)
    y=np.array([int(r['class_id']) for r in items])
    ids=np.array([r['source_id'] for r in items])
    for r in records:
        i=order[r['image_id']]
        j=SEEDS.index(int(r['seed']))
        m=MODES.index(r['method'])
        l=LEVELS.index(int(r['level']))
        v=int(r['y_pred'])
        q=float(r['retained'])
        require(pred[i,j,m,l]==-1 and 0<=v<4 and 0<=q<=1,'Duplicate or invalid')
        require(keep[i,l] in (-1,q) and (l or q==1),'Unpaired retention')
        require(r['transform']==('shift' if l else 'clean') and r['source_id']==ids[i]
                and r['split']==items[i]['split'] and int(r['class_id'])==int(r['y_true'])==y[i]
                and int(r['correct'])==int(v==y[i]),'Mismatched metadata')
        pred[i,j,m,l]=v
        keep[i,l]=q
    ok=(keep>=.9).all(1)
    require(all(int(r['eligible'])==int(ok[order[r['image_id']]]) for r in records),'Wrong common mask')
    return pred,keep,ok,y,ids


def score(records,items,features):
    pred,keep,ok,y,ids=reconstruct(records,items)
    require(features.shape==(3,2,3,len(y),32) and np.isfinite(features).all(),'Embeddings')
    correct=(pred==y[:,None,None,None]).astype(float)
    summary=dict(split=items[0]['split'],excluded=(keep<.9).sum(0).tolist(),
                 excluded_ids=[r['image_id'] for r,b in zip(items,ok) if not b])
    detail=[]
    for scope,mask in [('main',ok),('full',np.ones(len(y),bool))]:
        summary[scope]=aggregate(correct[mask],y[mask],ids[mask])
        if 'ba' not in summary[scope]:
            continue
        for j,seed in enumerate(SEEDS):
            for m,mode in enumerate(MODES):
                for l,level in enumerate(LEVELS):
                    cm=np.zeros((4,4),int)
                    np.add.at(cm,(y[mask],pred[mask,j,m,l]),1)
                    ba=summary[scope]['ba'][j][m]
                    diag=diagnostics(features[j,m,0][mask],features[j,m,l][mask])
                    detail.append(dict(scope=scope,seed=seed,method=mode,level=level,
                                       n=int(mask.sum()),matrix=cm.tolist(),ba=ba[l],
                                       delta=ba[l]-ba[0],**diag))
    return summary,detail


def examples(pred,ok,y):
    a,b=pred[:,0,0],pred[:,0,1]
    masks={'Потеря clean':(a[:,0]==y)&(b[:,0]!=y),
           'Разные ошибки':(a[:,2]!=y)&(b[:,2]!=y)&(a[:,2]!=b[:,2]),
           'Одна ошибка':(a==b).all(1)&(a==a[:,:1]).all(1)&(a[:,0]!=y)}
    return {k:int(np.flatnonzero(v&ok)[0]) if (v&ok).any() else None for k,v in masks.items()}
