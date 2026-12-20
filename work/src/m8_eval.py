"""NumPy replay of the sampler and spectral measurements."""
import numpy as np
from scipy.ndimage import gaussian_filter
from starter.protocol import eight_gaussians,stable_seed
from work.src.diffusion import predict,schedule,moments
from work.src.m7_eval import coverage


def power(x):
    return np.abs(np.fft.fft2(x,norm='ortho'))**2


def radii(n=64):
    f=np.fft.fftfreq(n)
    return np.hypot(f[:,None],f[None,:])


def radial(p):
    if p.shape!=(64,64):
        raise ValueError("Expected 64x64 power")
    bins=np.rint(64*radii()).astype(int).ravel()
    return np.bincount(bins,weights=p.ravel())/np.bincount(bins)


def tones():
    t=np.arange(64)/64
    return np.tile(.5+.25*np.sin(2*np.pi*4*t)+.002*np.sin(2*np.pi*22*t),(64,1))


def spectra(x,seed,c,mode='reflect'):
    rng=np.random.default_rng(seed)
    blur=gaussian_filter(x.astype(float),sigma=c['blur'],mode=mode)
    noisy=x+rng.normal(0,c['noise'],(c['repeats'],64,64))
    return np.stack([power(x),power(blur),power(noisy).mean(0)]),blur,noisy[0]


def analyze(images,ids,c):
    bands=(radii()>=.30)&(radii()<=.50)
    curves=[]
    values=[]
    for x,name in zip(images,ids,strict=True):
        p,_,_=spectra(x,stable_seed(name,'M8',c['noise'],c['seed']),c)
        curves.append([radial(q) for q in p])
        values.append(p[:,bands].mean(1))
    sine,_,_=spectra(tones(),24,c,'wrap')
    return dict(curves=np.array(curves),bands=np.array(values),sine=sine)


def diagnostics(s,a):
    x,_=eight_gaussians(4096,25)
    eps=np.random.default_rng(26).standard_normal(x.shape)
    rows=[]
    for t in (1,10,25,50,75,100):
        xt=s.forward(x,t,eps)
        guess=predict(a,xt,t,s.T)
        rows.append(dict(t=t,mse=float(((guess-eps)**2).mean()),
                         x0_mse=float(((s.recover(xt,t,guess)-x)**2).mean())))
    return rows


def summary(a,c):
    s=schedule(c)
    _,centers=eight_gaussians(1,17)
    b=a['bands'].mean(0)
    return dict(bar=float(s.bar[-1]),snr=float(2.01*s.bar[-1]/(1-s.bar[-1])),
                moments=moments(s),diagnostics=diagnostics(s,a),
                ddpm=coverage(a['path'][0],centers),gan=coverage(a['gan'],centers),
                real=coverage(a['real'],centers),band=b.tolist(),gain=float(b[2]-b[0]),
                first=float(a['loss'][:100].mean()),last=float(a['loss'][-100:].mean()),
                sine=a['sine'][:,0,[4,22]].tolist())

