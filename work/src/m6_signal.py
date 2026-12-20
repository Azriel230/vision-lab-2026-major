"""Synthetic tones, STFT, and teacher -> student soft targets."""
import numpy as np


def tone(freq, start, fs=8000, duration=.4):
    """One second, finite tone with 10 ms cosine ramps and exact sample delay."""
    offset,n = round(start*fs),round(duration*fs)
    if not 0<freq<fs/2 or offset<0 or offset+n>fs or n<2:
        raise ValueError("Invalid burst or frequency")
    t = np.arange(n)/fs
    wave = np.sin(2*np.pi*freq*t)
    length = max(1,min(round(.01*fs),n//2))
    ramp = .5-.5*np.cos(np.linspace(0,np.pi,length))
    wave[:length] *= ramp
    wave[-length:] *= ramp[::-1]
    result = np.zeros(fs)
    result[offset:offset+n] = wave
    return result


def stft(signal,fs=8000,window=400,hop=80):
    """No padding. Time in seconds, frequencies in Hz, complex one-sided STFT."""
    x = np.asarray(signal,float)
    if x.ndim!=1 or not np.isfinite(x).all() or not 3<=window<=x.size or hop<=0 or fs<=0:
        raise ValueError("Invalid STFT parameters")
    segments = np.lib.stride_tricks.sliding_window_view(x,window)[::hop]
    z = np.fft.rfft(segments*np.hanning(window),axis=1).T
    return (np.arange(z.shape[1])*hop+(window-1)/2)/fs,np.fft.rfftfreq(window,1/fs),z


def log_probs(values,t):
    v = np.asarray(values,float)
    if v.ndim!=1 or not v.size or not np.isfinite(v).all() or not 0<t<float('inf'):
        raise ValueError("Expected finite logits and positive T")
    a = (v-v.max())/t
    return a-np.log(np.exp(a).sum())


def distill(teacher,student,t):
    a,b = log_probs(teacher,t),log_probs(student,t)
    if a.shape!=b.shape:
        raise ValueError("Unmatched classes")
    kl = float(np.exp(a) @ (a-b))
    return dict(T=t,teacher=np.exp(a).tolist(),student=np.exp(b).tolist(),kl=kl,scaled=t*t*kl)


def centered_limit(teacher,student):
    a,b = np.asarray(teacher,float),np.asarray(student,float)
    return float(.5*np.mean(((a-a.mean())-(b-b.mean()))**2))

