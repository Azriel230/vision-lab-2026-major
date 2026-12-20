"""M6: compare the action of the same permutation on content and coordinates."""
import numpy as np
from work.src.attention import patchify,positions,projectors,multihead,memory
from work.src.m6_signal import tone,stft,distill,centered_limit

NAMES=['gradient','shapes','noise','constant']
MODES=['no-position','joint','content-only']
TONES=[(440,.1),(440,.3),(880,.1)]


def inputs(seed):
    rng=np.random.default_rng(seed)
    y,x=np.indices((64,64))
    gradient=np.stack([x/63,y/63,(x+y)/126])
    shapes=np.stack([((x-17)**2+(y-28)**2<14**2),((x>32)&(y<28)),(y>x)])
    images=np.stack([gradient,shapes,rng.uniform(size=gradient.shape),np.full_like(gradient,.5)])
    return dict(images=images.astype(np.float32),perm=rng.permutation(64),
                pos=positions(),**projectors(seed+1))


def discrepancy(a,b):
    return float(np.abs(a-b).max())


def evaluate(data,c):
    x=patchify(data['images']) @ data['embed']
    p,e=data['perm'],data['pos']
    if not np.array_equal(np.sort(p),np.arange(64)):
        raise ValueError('Invalid permutation')
    opts={k:c[k] for k in ('atol','rtol')}
    checks=[]
    visual={}
    for mode in MODES:
        base=x if mode=='no-position' else x+e
        moved=x[:,p]+e if mode=='content-only' else base[:,p]
        y,a=multihead(base,data)
        u,b=multihead(moved,data)
        target=y[:,p]
        target_map=a[:,:,p,:][:,:,:,p]
        visual[mode]=(a,b,target_map)
        for j,name in enumerate(NAMES):
            mean_u,mean_y=u[j].mean(0),y[j].mean(0)
            checks.append(dict(mode=mode,image=name,token_error=discrepancy(u[j],target[j]),
                map_error=discrepancy(b[j],target_map[j]),mean_error=discrepancy(mean_u,mean_y),
                original_error=discrepancy(u[j],y[j]),equivariant=bool(np.allclose(u[j],target[j],**opts)),
                invariant=bool(np.allclose(mean_u,mean_y,**opts)),
                map_ok=bool(np.allclose(b[j],target_map[j],**opts))))
    y,_=multihead(x,data)
    doubled,_=multihead(2*x,data)
    shapes=dict(image=list(data['images'].shape),patches=list(patchify(data['images']).shape),
                embedding=list(x.shape),positions=list(e.shape),qkv=[len(x),4,64,16],
                scores=list(a.shape),concat=list(y.shape),output=list(y.shape),mean=list(y.mean(1).shape))
    audio=[]
    spectra=[]
    for freq,start in TONES:
        t,f,z=stft(tone(freq,start))
        mag=np.abs(z)
        power=(mag**2).sum(axis=0)
        audio.append(dict(frequency=freq,start=start,peak_hz=float(f[mag.max(axis=1).argmax()]),
                          center_seconds=float(t@power/power.sum()),shape=list(z.shape)))
        spectra.append((t,f,mag))
    teacher,student=c['teacher'],c['student']
    summary=dict(shapes=shapes,checks=checks,nonlinearity=discrepancy(doubled,2*y),
                 memory=[memory(),memory(4),memory(cls=True)],audio=audio,
                 distillation=[distill(teacher,student,t) for t in (1,4)],
                 centered_limit=centered_limit(teacher,student))
    return summary,visual,spectra

