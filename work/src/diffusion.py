"""DDPM on points. beta[t-1] is beta_t; bar[t] is cumulative alpha at t."""
import numpy as np


class Schedule:
    def __init__(self,beta):
        self.beta=np.array(beta,dtype=float,copy=True)
        if self.beta.ndim!=1 or not self.beta.size or not np.all((0<self.beta)&(self.beta<1)):
            raise ValueError("Expected a nonempty vector with 0 < beta < 1")
        self.T=len(self.beta)
        self.alpha=1-self.beta
        self.bar=np.r_[1.,np.cumprod(self.alpha)]
        self.posterior=self.beta*(1-self.bar[:-1])/(1-self.bar[1:])

    def forward(self,x,t,eps):
        t=np.asarray(t)
        if t.dtype.kind not in 'iu' or np.any((t<0)|(t>self.T)):
            raise ValueError("Invalid forward time")
        if np.shape(x)!=np.shape(eps) or (t.ndim and t.shape!=np.shape(x)[:-1]):
            raise ValueError("Expected one time per point or a scalar")
        a=self.bar[t][...,None]
        return np.sqrt(a)*x+np.sqrt(1-a)*eps

    def recover(self,xt,t,eps):
        if not isinstance(t,(int,np.integer)) or not 0<=t<=self.T:
            raise ValueError("Invalid recovery time")
        a=self.bar[t]
        return (xt-np.sqrt(1-a)*eps)/np.sqrt(a)

    def reverse(self,xt,t,pred,noise=None):
        if not isinstance(t,(int,np.integer)) or not 1<=t<=self.T:
            raise ValueError("Invalid reverse time")
        i=t-1
        mean=(xt-self.beta[i]*pred/np.sqrt(1-self.bar[t]))/np.sqrt(self.alpha[i])
        if t==1:
            return mean
        if np.shape(noise)!=xt.shape:
            raise ValueError("One independent innovation per coordinate required")
        return mean+np.sqrt(self.posterior[i])*noise


def schedule(c):
    return Schedule(np.linspace(c['beta_start'],c['beta_end'],c['T']))


def predict(weights,x,t,T):
    h=np.column_stack([x,np.full(len(x),t/T)])
    for i in range(3):
        h=h@weights[f'w{i}'].T+weights[f'b{i}']
        if i<2:
            h=np.maximum(h,0)
    return h


def sample(s,weights,initial,seed):
    """Return all states indexed by mathematical time, including x_T."""
    rng=np.random.default_rng(seed)
    path=np.empty((s.T+1,*initial.shape))
    path[-1]=initial
    for t in range(s.T,0,-1):
        eps=predict(weights,path[t],t,s.T)
        noise=rng.standard_normal(initial.shape) if t>1 else None
        path[t-1]=s.reverse(path[t],t,eps,noise)
    return path


def moments(s,n=50000):
    x=np.broadcast_to([2.,-.5],(n,2))
    eps=np.random.default_rng(23).standard_normal(x.shape)
    result=[]
    for t in (0,1,25,50,75,100):
        xt=s.forward(x,t,eps)
        result.append(dict(t=t,mean=xt.mean(0).tolist(),expected=(x[0]*np.sqrt(s.bar[t])).tolist(),
                           variance=xt.var(0).tolist(),target=float(1-s.bar[t]),
                           oracle=float(abs(s.recover(xt,t,eps)-x).max())))
    return result

