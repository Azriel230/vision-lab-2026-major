"""CPU protocol with matched initialization, batches, and noise for both betas."""
import numpy as np
from PIL import Image
from sklearn.decomposition import PCA
import torch
from starter.make_manifest import digest
from starter.protocol import eight_gaussians
from work.src.generative import VAE, objective, mlp, d_step, g_step


def thumbnails(root,records):
    result=[]
    for r in records:
        if r['split'] not in ('train','validation'):
            raise ValueError('Forbidden split')
        path=root/r['image_path']
        if digest(path)!=r['image_sha256']:
            raise ValueError('Image changed: '+r['image_id'])
        with Image.open(path) as im:
            small=im.convert('L').resize((16,16),Image.Resampling.BILINEAR)
            result.append(np.asarray(small,np.float32).reshape(-1)/255)
    return np.stack(result)


def fit_vae(train,val,prior,beta,c):
    torch.manual_seed(c['seed'])
    net=VAE()
    opt=torch.optim.Adam(net.parameters(),lr=c['lr'])
    history=[]
    for _ in range(c['epochs']):
        totals=np.zeros(3)
        for indices in torch.randperm(len(train)).split(c['vae_batch']):
            batch=train[indices]
            losses=objective(batch,*net(batch),beta)
            opt.zero_grad(set_to_none=True)
            losses[0].backward()
            opt.step()
            totals+=len(batch)*np.array([v.item() for v in losses])
        history.append(totals/len(train))
    net.eval()
    with torch.no_grad():
        mu,lv=net.encode(val)
        path=torch.lerp(mu[0],mu[-1],torch.linspace(0,1,9)[:,None])
        return net,{'':net.decode(mu).numpy(),'_mu':mu.numpy(),'_lv':lv.numpy(),
                    '_prior':net.decode(prior).numpy(),'_interp':net.decode(path).numpy(),
                    '_history':np.array(history)}


def snapshot(model):
    return torch.cat([p.detach().flatten() for p in model.parameters()])


def fit_gan(c):
    seed,n=c['seed'],c['gan_batch']
    torch.manual_seed(seed)
    g,d=mlp(2),mlp(1)
    go,do=[torch.optim.Adam(m.parameters(),lr=c['lr']) for m in (g,d)]
    stream,_=eight_gaussians(n*c['steps'],seed)
    real,centers=eight_gaussians(1000,seed+1)
    fixed=torch.randn(1000,2,generator=torch.Generator().manual_seed(seed+2))
    history=[]
    for i,batch in enumerate(torch.from_numpy(stream).split(n)):
        if i==0:
            g0,d0=snapshot(g),snapshot(d)
        ld=d_step(g,d,do,batch,torch.randn(n,2))
        if i==0:
            g1,d1=snapshot(g),snapshot(d)
            assert all(p.grad is None for p in g.parameters())
        lg=g_step(g,d,go,torch.randn(n,2))
        if i==0:
            assert all(p.grad is None for p in d.parameters())
            delta=np.array([torch.linalg.norm(b-a).item() for a,b in
                            [(g0,g1),(d0,d1),(g1,snapshot(g)),(d1,snapshot(d))]])
        history.append((ld,lg))
    with torch.no_grad():
        fake=g(fixed)
        probs=torch.stack([d(torch.from_numpy(real)).sigmoid().mean(),d(fake).sigmoid().mean()])
    return g,d,dict(real=real,centers=centers,noise=fixed.numpy(),fake=fake.numpy(),
                    gan_history=np.array(history),delta=delta,probs=probs.numpy())


def fit(train,val,c,path):
    torch.set_num_threads(1)
    pca=PCA(n_components=8,svd_solver='full').fit(train)
    prior=torch.randn(64,8,generator=torch.Generator().manual_seed(c['seed']+3))
    a=dict(train=train,val=val,pca=pca.inverse_transform(pca.transform(val)),
           axes=pca.components_,center=pca.mean_,z=prior.numpy())
    path.mkdir(exist_ok=True,parents=True)
    for beta in (0,1):
        net,result=fit_vae(torch.from_numpy(train),torch.from_numpy(val),prior,beta,c)
        a.update({'b'+str(beta)+k:v for k,v in result.items()})
        torch.save(net.state_dict(),path/f'b{beta}.pt')
    g,d,result=fit_gan(c)
    torch.save(g.state_dict(),path/'generator.pt')
    torch.save(d.state_dict(),path/'discriminator.pt')
    a.update(result)
    return a

