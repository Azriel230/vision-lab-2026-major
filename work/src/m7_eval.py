"""Recompute diagnostics from portable arrays, without torch."""
import numpy as np
from starter.protocol import eight_gaussians


def coverage(points,centers):
    x,c = np.asarray(points,float),np.asarray(centers,float)
    if x.shape!=(1000,2) or c.shape!=(8,2) or not np.isfinite(x).all() or not np.isfinite(c).all():
        raise ValueError("Expected 1000 finite points and eight centers")
    dist = np.linalg.norm(x[:,None]-c,axis=2)
    counts = (dist<=.3).sum(0)
    return dict(counts=counts.tolist(),covered=int((counts>=10).sum()),
                outside=float((dist.min(1)>.3).mean()))


def error(x,y):
    return .5*np.square(x.astype(float)-y).sum(-1)


def nearest(x,train):
    ds = np.stack([error(train,row) for row in x])
    return ds.argmin(1),ds.min(1)


def summary(a):
    val,train = a['val'],a['train']
    _,centers = eight_gaussians(1,17)
    s = dict(real=coverage(a['real'],centers),fake=coverage(a['fake'],centers),
             val_nn=float(nearest(val,train)[1].mean()))
    for name in ('pca','b0','b1'):
        v = error(val,a[name])
        row = dict(mean=float(v.mean()),sd=float(v.std(ddof=1)),mse=float(v.mean()/128),
                   worst=int(v.argmax()))
        if name!='pca':
            mu,lv = a[name+'_mu'].astype(float),a[name+'_lv'].astype(float)
            samples = a[name+'_prior']
            ids,dist = nearest(samples,train)
            row.update(kl=float(.5*(mu**2+np.exp(lv)-1-lv).sum(1).mean()),
                       spread=float(mu.std(0).mean()),nn=float(dist.mean()),
                       unique=int(np.unique(ids).size),diversity=float(samples.std(0).mean()))
        s[name]=row
    s['wins0']=int((error(val,a['b0'])<error(val,a['b1'])).sum())
    return s

