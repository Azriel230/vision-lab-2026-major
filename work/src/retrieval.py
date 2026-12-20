"""No labels required to rank clean gallery vectors."""
import numpy as np


def unit(a):
    x = np.asarray(a,dtype=np.float64)
    if x.ndim!=2 or not np.isfinite(x).all():
        raise ValueError('Expected finite matrix')
    n = np.linalg.norm(x,axis=1,keepdims=True)
    return np.divide(x,n,out=np.zeros_like(x),where=n>0),n[:,0]>0


def rank(q,g,queries,gallery,k=5):
    a,ok = unit(q)
    b,valid = unit(g)
    ids = np.asarray(gallery)
    if (k<=0 or len(a)!=len(queries) or len(ids)!=len(b)
            or len(set(gallery))!=len(b) or len(set(queries))!=len(a)):
        raise ValueError('Invalid IDs or k')
    results = []
    for query,good,sim in zip(queries,ok,a@b.T):
        eligible = np.where(valid & (ids!=query))[0]
        order = np.lexsort((ids[eligible],-sim[eligible]))
        results.append(ids[eligible[order[:k]]].tolist() if good else [])
    return results


def macro(y,values):
    y,v = np.asarray(y),np.asarray(values,float)
    if set(y.tolist())!={0,1,2,3} or len(y)!=len(v):
        raise ValueError('Missing class or row')
    return float(np.mean([v[y==c].mean() for c in range(4)]))


def diagnostics(x,y):
    a,va = unit(x)
    b,vb = unit(y)
    ok = va & vb
    u = b[vb]
    var = u.var(0) if len(u) else np.zeros(b.shape[1])
    return dict(s_T=float((a[ok]*b[ok]).sum(1).mean()) if ok.any() else None,
                cross=float((u@u.T)[np.triu_indices(len(u),1)].mean()) if len(u)>1 else None,
                variance=var.tolist(),mean_var=float(var.mean()),zeros=int((~vb).sum()),
                collapsed=bool(len(u)<2 or var.sum()<1e-10))
