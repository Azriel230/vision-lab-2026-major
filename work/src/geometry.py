"""M3. Only SIFT and homography fitting are delegated to OpenCV."""
import hashlib
import cv2
import numpy as np
from work.src.m3_metrics import METHODS, subset, errors, project


def matrix(w,h,angle,scale,shift):
    a = cv2.getRotationMatrix2D(((w-1)/2,(h-1)/2),angle,scale)
    a[0,2] += shift*w
    return np.vstack([a,[0.,0.,1.]])


def load(root,row):
    if row['split'] not in ('train','validation'):
        raise ValueError('No test images')
    raw = (root/'data/oxford-iiit-pet'/row['image_path']).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=row['image_sha256']:
        raise ValueError(row['image_id'])
    a = cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_GRAYSCALE)
    h,w = a.shape
    factor = 256/max(w,h)
    return cv2.resize(a,(max(1,round(w*factor)),max(1,round(h*factor))),
                      interpolation=cv2.INTER_AREA if factor<=1 else cv2.INTER_LINEAR)


def sift(gray):
    # 1. DoG extrema across scales determine candidate locations and scales.
    # 2. Refine position and reject low-contrast and edge-like responses.
    # 3. Assign dominant local orientation(s) to compensate for rotation.
    # 4. Accumulate and normalize local orientation histograms (4 x 4 x 8).
    return cv2.SIFT_create().detectAndCompute(gray,None)


def distances(a,b):
    a,b = np.asarray(a,float),np.asarray(b,float)
    if a.ndim!=2 or b.ndim!=2 or a.shape[1]!=b.shape[1]:
        raise ValueError('Incompatible descriptors')
    sq = (a*a).sum(1)[:,None]+(b*b).sum(1)[None,:]-2*(a@b.T)
    return np.sqrt(np.maximum(0,sq))


def nearest(a,b):
    """One NN per query. Keep d2 only if another candidate exists."""
    if a is None or b is None or not len(a) or not len(b):
        return []
    d = distances(a,b)
    order = np.argsort(d,axis=1,kind='stable')[:,:2]
    return [(i,int(js[0]),float(d[i,js[0]]),float(d[i,js[1]]) if len(js)>1 else None)
            for i,js in enumerate(order)]


def spatial_ok(x):
    x = np.unique(x,axis=0)
    if len(x)<4 or np.linalg.matrix_rank(x-x.mean(0))<2:
        return False
    if len(x)==4:
        return all(np.linalg.matrix_rank(np.c_[np.delete(x,i,axis=0),np.ones(3)])==3
                   for i in range(4))
    return True


def estimate(matches,robust=False,seed=17):
    def fail(reason):
        return dict(H=None,status=reason),np.zeros(len(matches),bool)
    if len(matches)<4:
        return fail('too_few')
    p,q = [np.array([m[k] for m in matches],float) for k in ('p','q')]
    if not spatial_ok(p) or not spatial_ok(q):
        return fail('degenerate')
    cv2.setRNGSeed(seed)
    try:
        h,mask = cv2.findHomography(p,q,cv2.RANSAC if robust else 0,
                                    3.,maxIters=2000,confidence=.995)
    except cv2.error:
        return fail('opencv_error')
    if h is None or mask is None or not np.isfinite(h).all() or np.linalg.matrix_rank(h)<3:
        return fail('invalid_H')
    keep = mask.ravel().astype(bool) if robust else np.ones(len(p),bool)
    if not spatial_ok(p[keep]) or not spatial_ok(q[keep]):
        return fail('degenerate_consensus')
    return dict(H=h.tolist(),status='ok'),keep


def match(kp,des,kq,other):
    return [dict(p=list(kp[i].pt),q=list(kq[j].pt),d1=a,d2=b,consensus=False)
            for i,j,a,b in nearest(des,other)]


def evaluate(root,samples,cfg,tau=None,out=None):
    cv2.setNumThreads(1)
    pairs = []
    for idx,row in enumerate(samples):
        if row['split']!=('train' if tau is None else 'validation'):
            raise ValueError('Split mismatch')
        a = load(root,row)
        h,w = a.shape
        kp,des = sift(a)
        for case,args in cfg['transforms'].items():
            gt = matrix(w,h,*args)
            b = cv2.warpAffine(a,gt[:2],(w,h),flags=cv2.INTER_LINEAR,borderValue=128)
            kq,other = sift(b)
            pair = dict(id=row['image_id'],split=row['split'],case=case,size=[w,h],
                        gt=gt.tolist(),keypoints=[len(kp),len(kq)],matches=match(kp,des,kq,other))
            if tau is not None:
                pair['fits'] = {}
                for method in METHODS:
                    robust = method==METHODS[-1]
                    candidates = subset(pair,'ratio' if robust else method,tau)
                    fit,mask = estimate(candidates,robust,cfg['seed'])
                    if fit['H'] is not None:
                        try:
                            for pt in ((0,0),(w-1,0),(0,h-1),(w-1,h-1)):
                                project(fit['H'],pt)
                        except ValueError:
                            fit = dict(H=None,status='infinite_corner')
                            mask[:] = False
                    if robust:
                        for m,ok in zip(candidates,mask):
                            m['consensus'] = bool(ok)
                    pair['fits'][method] = fit
                if idx==0 and case=='B':
                    panels(a,b,kp,kq,pair,tau,out)
            pairs.append(pair)
    return pairs


def pyplot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


def panels(a,b,kp,kq,pair,tau,out):
    plt = pyplot()
    fig,axes = plt.subplots(1,2,figsize=(9,4),layout='constrained')
    for ax,img,points,title in zip(axes,[a,b],[kp,kq],['Оригинал','B · −20°, ×1,1, +10%']):
        ax.imshow(img,cmap='gray',vmin=0,vmax=255)
        for k in sorted(points,key=lambda k:-k.response)[:16]:
            r = k.size/2
            x,y = k.pt
            t = np.deg2rad(k.angle)
            ax.add_patch(plt.Circle((x,y),r,fill=False,color='#00e8ff'))
            ax.plot([x,x+r*np.cos(t)],[y,y+r*np.sin(t)],color='#ffb528',lw=2)
        ax.set_title(f'{title} · {len(points)} точек')
        ax.axis('off')
    fig.suptitle(pair['id']+' • масштаб и ориентация сильнейших точек SIFT')
    fig.savefig(out/'stage.png',dpi=130)
    plt.close(fig)
    fig,axes = plt.subplots(3,1,figsize=(8,10),layout='constrained')
    for ax,method in zip(axes,METHODS):
        matches = subset(pair,method,tau)
        e = errors(pair,matches)
        ax.imshow(np.hstack([a,b]),cmap='gray',vmin=0,vmax=255)
        for i in np.linspace(0,len(e)-1,min(len(e),28),dtype=int):
            m = matches[i]
            x,y = m['p']
            u,v = m['q']
            ax.plot([x,u+a.shape[1]],[y,v],'.-',lw=1,ms=4,
                    color='#50fdd3' if e[i]<=3 else '#ff533d')
        ax.axis('off')
        ax.set_title(f'{method}   •   верны {sum(v<=3 for v in e)} из {len(e)}   •   показано {min(len(e),28)}')
    fig.suptitle(pair['id']+' / B     Бирюзовый ≤ 3 px    •    Красный > 3 px')
    fig.savefig(out/'matches.png',dpi=125)
    plt.close(fig)


def chart(records,out):
    plt = pyplot()
    fig,ax = plt.subplots(figsize=(10,5.2),layout='constrained')
    for method,color,marker in zip(METHODS,['#345678','#d47920','#008773'],['o','s','x']):
        group = [r for r in records if r['method']==method]
        vals = [100*r['fraction'] if r['fraction'] is not None else np.nan for r in group]
        ax.plot(vals,marker=marker,label=method,color=color,lw=1.3)
    ax.set_xticks(range(len(group)),[r['image_id']+' '+r['case'] for r in group],rotation=42,ha='right')
    ax.set_ylim(0,105)
    ax.grid(axis='y',alpha=.25)
    ax.legend(ncol=3,loc='lower center')
    ax.set_ylabel('Доля верных совпадений, %')
    ax.set_title('Validation  •  проверка по известной геометрии  •  порог 3 px')
    fig.savefig(out/'comparison.png',dpi=130)
    plt.close(fig)
