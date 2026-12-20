"""Train an epsilon predictor on fresh samples from the M7 mixture."""
import numpy as np
import torch
from torch import nn
from starter.protocol import eight_gaussians
from work.src.diffusion import schedule


def network():
    return nn.Sequential(nn.Linear(3,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU(),nn.Linear(64,2))


def export(net):
    arrays={}
    for i,layer in enumerate(net[::2]):
        arrays[f'w{i}']=layer.weight.detach().numpy().astype(float)
        arrays[f'b{i}']=layer.bias.detach().numpy().astype(float)
    return arrays


def fit(c):
    torch.set_num_threads(1)
    torch.manual_seed(c['seed'])
    n=c['batch']
    model=network()
    opt=torch.optim.Adam(model.parameters(),lr=c['lr'])
    stream,_=eight_gaussians(n*c['steps'],c['seed'])
    s=schedule(c)
    bar=torch.tensor(s.bar,dtype=torch.float32)
    losses=[]
    for x in torch.from_numpy(stream).split(n):
        t=torch.randint(1,s.T+1,(n,1))
        eps=torch.randn_like(x)
        xt=bar[t].sqrt()*x+(1-bar[t]).sqrt()*eps
        pred=model(torch.cat([xt,t/s.T],dim=1))
        loss=nn.functional.mse_loss(pred,eps)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return dict(loss=np.array(losses),**export(model))

