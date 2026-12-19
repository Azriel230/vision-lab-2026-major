"""Проверка в рабочих координатах, без OpenCV и исходных изображений."""
import math
from statistics import mean, median

METHODS = ('NN', 'ratio', 'ratio+RANSAC')


def project(h, p):
    x, y = p
    a, b, w = [u*x + v*y + c for u,v,c in h]
    if abs(w) < 1e-12:
        raise ValueError('Point at infinity')
    return a/w, b/w


def accept(d1, d2, tau):
    return d2 is not None and d2 > 0 and d1 < tau*d2


def subset(pair, method, tau):
    if method not in METHODS:
        raise ValueError(method)
    return [m for m in pair['matches'] if method == 'NN' or
            (accept(m['d1'],m['d2'],tau) and (method == 'ratio' or m['consensus']))]


def errors(pair, matches):
    return [math.dist(project(pair['gt'],m['p']),m['q']) for m in matches]


def tune(train, grid):
    if not train or any(p['split'] != 'train' for p in train):
        raise ValueError('train only')
    scores = []
    for tau in grid:
        values = []
        for pair in train:
            candidates = subset(pair,'ratio',tau)
            positives = sum(e <= 3 for e in errors(pair,pair['matches']))
            tp = sum(e <= 3 for e in errors(pair,candidates))
            values.append(2*tp/max(1,positives+len(candidates)))
        scores.append(dict(tau=tau, f1=mean(values)))
    return dict(grid=scores, tau=max(scores,key=lambda s:(s['f1'],-s['tau']))['tau'])


def measure(pair, method, tau):
    e = errors(pair,subset(pair,method,tau))
    n = len(e)
    good = sum(d <= 3 for d in e)
    fit = pair['fits'][method]
    h = fit['H']
    w,y = pair['size']
    corners = [(0,0),(w-1,0),(0,y-1),(w-1,y-1)]
    return dict(image_id=pair['id'],case=pair['case'],method=method,n=n,good=good,
                fraction=good/n if n else None, error=median(e) if n else None,
                failure=int(h is None), status=fit['status'],
                corner=mean(math.dist(project(h,p),project(pair['gt'],p)) for p in corners)
                if h is not None else None)


def aggregate(rows):
    def stat(key, fn):
        values = [r[key] for r in rows if r[key] is not None]
        return fn(values) if values else None
    return dict(total=len(rows), valid=sum(r['n']>0 for r in rows),
                failures=sum(r['failure'] for r in rows), rate=stat('failure',mean),
                fraction=stat('fraction',mean), error=stat('error',median),
                corner=stat('corner',median), matches=sum(r['n'] for r in rows),
                good=sum(r['good'] for r in rows))


def summary(pairs,tau):
    rows = [measure(p,m,tau) for p in pairs for m in METHODS]
    stats = {case:{m:aggregate([r for r in rows if r['method']==m and
                               (case=='all' or r['case']==case)]) for m in METHODS}
             for case in ('all','A','B')}
    return rows,stats
