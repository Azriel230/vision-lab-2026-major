"""Train matched CNN protocols, freeze encoders, fit downstream probes."""
import pickle
import platform
import time
import numpy as np
import torch
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from work.src.m4_models import (CNN,VIEWS,data,batches,clip_features,SmallCNN,
                               sync,timed,tensor,projection,nt_xent,augment)
from work.src.retrieval import unit,macro
from work.src.features import hog_lite,gray64,pixels
from work.scripts.m2 import rows,read,sha


def train_encoder(x,order,initial,c,device,brightness):
    torch.manual_seed(c['seed'])
    model=SmallCNN()
    model.load_state_dict(initial)
    encoder=model.encoder.to(device)
    head=projection().to(device)
    params=list(encoder.parameters())+list(head.parameters())
    opt=torch.optim.Adam(params,lr=c['lr'])
    rng=np.random.default_rng(c['seed'])
    losses=[]
    sync(device)
    start=time.perf_counter()
    for epoch in order:
        for batch in torch.tensor(epoch).split(c['batch']):
            xb=x[batch]
            a,b=[augment(xb,rng,c,brightness) for _ in range(2)]
            z=head(encoder(torch.cat([a,b]).to(device)))
            loss=nt_xent(*z.chunk(2),tau=c['tau'])
            if not torch.isfinite(loss):
                raise ValueError('Non-finite NT-Xent')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
    sync(device)
    return encoder,dict(steps=len(losses),seconds=time.perf_counter()-start,
                        trainable=sum(p.numel() for p in params),loss=losses)


def fit_probe(x,y,v,labels,c):
    models=[]
    start=time.perf_counter()
    for C in c['C']:
        pipe=make_pipeline(StandardScaler(),LogisticRegression(C=C,solver='lbfgs',max_iter=2000,
                                                              random_state=c['seed']))
        pipe.fit(x,y)
        score=macro(labels,pipe.predict(v)==labels)
        models.append((score,C,pipe))
    best=max(models,key=lambda m:m[0])
    return best[2],dict(C=best[1],grid=[m[0] for m in models],seconds=time.perf_counter()-start,
                        parameters=int(best[2][-1].coef_.size+best[2][-1].intercept_.size))


def experiment(work,c,device,folder):
    out=work/'results/m4'
    ck=work/'checkpoints/m4'
    ck.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(min(4,torch.get_num_threads()))
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    train,val=[data(work,s) for s in ('train','validation')]
    ids=[s[0]['image_id'] for s in train]
    order=[[ids.index(i) for i in e['ids']] for e in read(work/'results/m1/schedule.json')]
    if len(order)!=10 or len(ids)!=120 or any(sorted(e)!=list(range(120)) for e in order):
        raise ValueError('Invalid training schedule')
    m1=work/'checkpoints/m1'
    initial=torch.load(m1/'initial.pt',map_location='cpu',weights_only=True)
    old=torch.load(m1/'cnn-plain.pt',map_location='cpu',weights_only=True)
    if old['method']!='cnn-plain' or old['steps']!=40 or old['manifest_sha256']!=sha(work/'manifests/manifest.csv'):
        raise ValueError('Wrong M1 checkpoint')
    clip,meta=clip_features(work,train,val,c,device,folder)
    features={'clip_'+k:v for k,v in clip.items()}
    cost={'clip':dict(steps=0,seconds=0,trainable=0,**meta)}
    enc={}
    for name,state,path in [('random',initial,'initial.pt'),('supervised',old['model'],'cnn-plain.pt')]:
        net=SmallCNN()
        net.load_state_dict(state)
        enc[name]=net.encoder
        if name=='supervised':
            oldhead=net.head.to(device).eval().requires_grad_(False)
        cost[name]=dict(steps=0,seconds=0,trainable=0,bytes=(m1/path).stat().st_size)
    oldinfo=read(work/'results/m1/summary.json')
    cost['supervised'].update(steps=40,seconds=oldinfo['models']['cnn-plain']['seconds'],
                             trainable=oldinfo['parameters'])
    x=tensor([s[1] for s in train])
    for name in CNN[2:]:
        enc[name],cost[name]=train_encoder(x,order,initial,c,device,name=='contrastive')
        path=ck/(name+'.pt')
        torch.save(enc[name].state_dict(),path)
        cost[name]['bytes']=path.stat().st_size
        enc[name].load_state_dict(torch.load(path,map_location=device,weights_only=True))
    for name,net in enc.items():
        net.to(device).eval().requires_grad_(False)
        cost[name]['params']=sum(p.numel() for p in net.parameters())
        with torch.inference_mode():
            cost[name]['ms']=timed(lambda:net(tensor([val[0][1]]).to(device)).cpu(),device)
    hand={'pixels16':pixels,'HOG-lite':lambda a:hog_lite(gray64(a))}
    for name,fn in hand.items():
        cost[name]=dict(steps=0,trainable=0,seconds=0,bytes=0,params=0,
                        ms=timed(lambda:fn(val[0][1]),'cpu'))
    with torch.inference_mode():
        for key,images,retained in batches(train,val):
            if retained is not None:
                features['keep_'+key]=retained
            x=tensor(images).to(device)
            for name,net in enc.items():
                f=torch.cat([net(b) for b in x.split(32)])
                features[name+'_'+key]=f.cpu().numpy()
                if name=='supervised':
                    features['head_'+key]=oldhead(f).cpu().numpy()
            for name,fn in hand.items():
                features[name+'_'+key]=np.stack([fn(i) for i in images])
    y,yv=[np.array([int(r['class_id']) for r,_,_ in samples]) for samples in (train,val)]
    probes={}
    for name in [*CNN,*hand]:
        pipe,probes[name]=fit_probe(features[name+'_gallery'],y,features[name+'_v0'],yv,c)
        path=ck/(name+'.pkl')
        path.write_bytes(pickle.dumps(pipe))
        probes[name]['bytes']=path.stat().st_size
        for i in range(len(VIEWS)):
            features[name+'_pred'+str(i)]=pipe.predict(features[name+'_v'+str(i)])
    text=unit(features['clip_text'].reshape(12,-1))[0].reshape(3,4,-1)
    grid=[macro(yv,(unit(clip['v0'])[0]@t.T).argmax(1)==yv) for t in text]
    idx=int(np.argmax(grid))
    oldpred={r['image_id']:int(r['y_pred']) for r in rows(work/'results/m1/predictions.csv')
             if r['method']=='cnn-plain' and r['transform']=='clean'}
    if not np.array_equal(features['head_v0'].argmax(1),[oldpred[r['image_id']] for r,_,_ in val]):
        raise ValueError('M1 clean predictions differ. Check the device and checkpoint.')
    np.savez_compressed(out/'features.npz',**features)
    info=dict(cost=cost,probes=probes,templates=grid,prompt=idx,device=device,
              hardware=torch.cuda.get_device_name(0) if device=='cuda' else platform.machine(),
              torch=str(torch.__version__),numpy=np.__version__,sklearn=sklearn.__version__,
              system=platform.platform(),python=platform.python_version(),
              weights={p.name:sha(p) for p in ck.iterdir() if p.is_file()})
    return features,info,train,val
