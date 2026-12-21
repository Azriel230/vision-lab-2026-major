"""Six CPU fits with matched initialization and schedules. Test is loaded only by the final CLI."""
import hashlib,time,platform
import numpy as np
import torch
from PIL import Image
from work.src.cnn import SmallCNN
from work.src.m1_data import inputs,view,schedule
from work.scripts.m1 import step,benchmark
from work.scripts.m2 import sha
from work.src.m9_stats import SEEDS,MODES,LEVELS,require


def load(work,items):
    result=[]
    root=work/'data/oxford-iiit-pet'
    for r in items:
        for k in ('image','mask'):
            require(sha(root/r[k+'_path'])==r[k+'_sha256'],'Image changed '+r['image_id'])
        with Image.open(root/r['image_path']) as im,Image.open(root/r['mask_path']) as mask:
            rgb=np.array(im.convert('RGB'))
            raw=np.array(mask)
        require(raw.shape==rgb.shape[:2] and (raw==1).any(),'Trimap')
        result.append((r,rgb,raw))
    return result


def binary(data):
    return [(r,x,mask==1) for r,x,mask in data]


def digest(model):
    return hashlib.sha256(b''.join(x.detach().numpy().tobytes() for x in model.parameters())).hexdigest()


def timed_pilot(data):
    torch.set_num_threads(2)
    torch.manual_seed(17)
    net=SmallCNN()
    opt=torch.optim.Adam(net.parameters(),lr=.001)
    rng=np.random.default_rng(17)
    y=torch.tensor([int(r['class_id']) for r,_,_ in data[:32]])
    start=time.perf_counter()
    for _ in range(20):
        step(net,opt,inputs(data[:32],rng.uniform(-5,5,32)),y)
    return time.perf_counter()-start


def training(data,c,ck):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    data=binary(data)
    pilot=timed_pilot(data)
    require(2*pilot<=1200,'Pilot exceeds preregistered budget')
    info=dict(torch=str(torch.__version__),numpy=np.__version__,python=platform.python_version(),
              platform=platform.platform(),device='CPU',pilot20=pilot,runs=[])
    ck.mkdir(parents=True,exist_ok=True)
    trained={}
    orders={}
    y=torch.tensor([int(r['class_id']) for r,_,_ in data])
    for seed in SEEDS:
        torch.manual_seed(seed)
        initial=SmallCNN().state_dict()
        epochs=schedule(len(data),dict(c,seed=seed))
        orders[str(seed)]=[dict(ids=[data[i][0]['image_id'] for i in ids],aug=aug) for ids,aug in epochs]
        for method in MODES:
            net=SmallCNN()
            net.load_state_dict(initial)
            initial_hash=digest(net)
            opt=torch.optim.Adam(net.parameters(),lr=c['lr'])
            start=time.perf_counter()
            losses=[]
            for order,aug in epochs:
                x=inputs([data[i] for i in order],aug if method=='shift' else [0]*len(order))
                for bx,by in zip(x.split(32),y[order].split(32),strict=True):
                    losses.append(step(net,opt,bx,by))
                    require(time.perf_counter()-start<=1200,'Run timeout')
            elapsed=time.perf_counter()-start
            name=f'{seed}-{method}'
            path=ck/(name+'.pt')
            torch.save(net.state_dict(),path)
            net.eval()
            trained[name]=net
            info['runs'].append(dict(name=name,seed=seed,method=method,initial=initial_hash,
                    final=digest(net),sha256=sha(path),size=path.stat().st_size,steps=len(losses),
                    seconds=elapsed,params=sum(p.numel() for p in net.parameters()),
                    ms=benchmark(net,view(data[0],0)[0][None]),losses=losses))
    return trained,orders,info


@torch.inference_mode()
def evaluate(trained,raw):
    data=binary(raw)
    records=[]
    values=[[view(s,l) for s in data] for l in LEVELS]
    common=np.array([[v[1]>=.9 for v in level] for level in values]).all(0)
    features=np.empty((3,2,3,len(data),32),np.float32)
    for j,seed in enumerate(SEEDS):
        for m,method in enumerate(MODES):
            name=f'{seed}-{method}'
            net=trained[name]
            for l,level in enumerate(LEVELS):
                x=torch.stack([v[0] for v in values[l]])
                z=torch.cat([net.encoder(b) for b in x.split(32)])
                features[j,m,l]=z.numpy()
                pred=net.head(z).argmax(1).tolist()
                for i,(r,_,_) in enumerate(data):
                    y=int(r['class_id'])
                    records.append(dict(run_id='M9-'+name,method=method,seed=seed,split=r['split'],
                        image_id=r['image_id'],source_id=r['source_id'],class_id=y,
                        transform='shift' if level else 'clean',level=level,y_true=y,y_pred=pred[i],
                        correct=int(pred[i]==y),eligible=int(common[i]),retained=values[l][i][1],
                        dx=values[l][i][2],cropped_object=int(values[l][i][1]<.9)))
    return records,features,np.array([[v[0].permute(1,2,0).numpy() for v in level] for level in values])

