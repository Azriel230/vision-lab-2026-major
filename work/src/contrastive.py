"""M4. Two separate views in contiguous halves, all anchors contribute."""
import torch
from torch import nn
from torch.nn import functional as F


def positives(n, device=None):
    if n < 2:
        raise ValueError('At least two photos')
    return (torch.arange(2*n,device=device)+n) % (2*n)


def nt_xent(a,b,tau=.2):
    if a.ndim!=2 or a.shape!=b.shape or not 0 < tau < float('inf'):
        raise ValueError('Expected equal [N,D] and positive temperature')
    target = positives(len(a),a.device)
    z = F.normalize(torch.cat([a,b]),dim=1)
    logits = z @ z.T / tau
    logits = logits.masked_fill(torch.eye(len(z),device=z.device,dtype=torch.bool),-torch.inf)
    return F.cross_entropy(logits,target)


def projection():
    return nn.Sequential(nn.Linear(32,32),nn.ReLU(),nn.Linear(32,16))


def augment(x,rng,cfg,brightness=True):
    """Translate independently on two axes on 64x64, then scale brightness."""
    n,_,h,w = x.shape
    offsets = rng.uniform(-cfg['shift'],cfg['shift'],(n,2))
    gains = rng.uniform(*cfg['brightness'],n)
    out = torch.full_like(x,128/255)
    for i,((u,v),g) in enumerate(zip(offsets,gains)):
        dx,dy = round(w*u),round(h*v)
        out[i,:,max(0,dy):h+min(0,dy),max(0,dx):w+min(0,dx)] = (
            x[i,:,max(0,-dy):h-max(0,dy),max(0,-dx):w-max(0,dx)])
        if brightness:
            out[i].mul_(float(g)).clamp_(0,1)
    return out
