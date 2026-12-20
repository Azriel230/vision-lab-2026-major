"""M7. Stochastic encoder and alternating non-saturating GAN updates."""
import torch
from torch import nn

class VAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Sequential(nn.Linear(256,64), nn.ReLU())
        self.mu = nn.Linear(64,8)
        self.logvar = nn.Linear(64,8)
        self.decode = nn.Sequential(nn.Linear(8,64), nn.ReLU(), nn.Linear(64,256), nn.Sigmoid())

    def encode(self,x):
        h = self.hidden(x)
        return self.mu(h), self.logvar(h)

    def forward(self,x,eps=None):
        mu,lv = self.encode(x)
        return self.decode(reparameterize(mu,lv,eps)), mu, lv


def reparameterize(mu,lv,eps=None):
    if eps is None:
        eps = torch.randn_like(mu)
    if not mu.shape == lv.shape == eps.shape:
        raise ValueError("Incompatible latent shapes")
    return mu + (.5*lv).exp()*eps


def kl(mu,lv):
    """One KL per image, summed across latent coordinates."""
    return .5*(mu.square()+lv.exp()-1-lv).sum(-1)


def objective(x,xhat,mu,lv,beta):
    rec = .5*(x-xhat).square().sum(-1).mean()
    reg = kl(mu,lv).mean()
    return rec+beta*reg, rec, reg


def mlp(out):
    return nn.Sequential(nn.Linear(2,64), nn.LeakyReLU(.2), nn.Linear(64,64),
                         nn.LeakyReLU(.2), nn.Linear(64,out))


bce = nn.BCEWithLogitsLoss()


def d_step(g,d,opt,real,z):
    g.zero_grad(set_to_none=True)
    opt.zero_grad(set_to_none=True)
    a,b = d(real), d(g(z).detach())
    loss = bce(a,torch.ones_like(a)) + bce(b,torch.zeros_like(b))
    loss.backward()
    opt.step()
    return loss.item()


def g_step(g,d,opt,z):
    d.zero_grad(set_to_none=True)
    opt.zero_grad(set_to_none=True)
    flags = [p.requires_grad for p in d.parameters()]
    try:
        d.requires_grad_(False)
        logits = d(g(z))
        loss = bce(logits,torch.ones_like(logits))
        loss.backward()
        opt.step()
        return loss.item()
    finally:
        for p,flag in zip(d.parameters(),flags):
            p.requires_grad_(flag)

