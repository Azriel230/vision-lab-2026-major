"""Training and frozen embedding extraction. Never loads test photos."""
import hashlib
from pathlib import Path
import time
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from work.src.cnn import SmallCNN
from work.src.contrastive import augment,nt_xent,projection
from work.src.features import distort
from work.src.m2_metrics import CONDITIONS
from work.scripts.m2 import read,rows,sha

BREEDS=['Abyssinian','Bengal','beagle','pug']
VIEWS=CONDITIONS+[('gray_background',0),('background_only',0)]
CNN=['random','supervised','contrastive','shift-only']


def data(work,split):
    if split not in ('train','validation'):
        raise ValueError('M4 evaluation is locked to validation')
    samples=[]
    root=work/'data/oxford-iiit-pet'
    for r in rows(work/'manifests/manifest.csv'):
        if r['split']!=split:
            continue
        for key in ('image','mask'):
            if sha(root/r[key+'_path'])!=r[key+'_sha256']:
                raise ValueError(r['image_id'])
        with Image.open(root/r['image_path']) as im, Image.open(root/r['mask_path']) as mask:
            samples.append((r,np.array(im.convert('RGB')),np.array(mask)))
    return samples


def batches(train,val):
    yield 'gallery',[s[1] for s in train],None
    for i,(t,l) in enumerate(VIEWS):
        values=[distort(a,b,t,l,r['image_id']) for r,a,b in val]
        yield 'v'+str(i),[v[0] for v in values],np.array([v[1] for v in values])


def tensor(images):
    a=np.stack([np.asarray(Image.fromarray(x).resize((64,64),Image.Resampling.BILINEAR)) for x in images])
    return torch.from_numpy(a).permute(0,3,1,2).float()/255


def sync(device):
    if str(device).startswith('cuda'):
        torch.cuda.synchronize()


def timed(fn,device):
    times=[]
    for i in range(25):
        sync(device)
        start=time.perf_counter()
        fn()
        sync(device)
        if i>=5:
            times.append((time.perf_counter()-start)*1000)
    return float(np.median(times))


@torch.inference_mode()
def clip_features(work,train,val,c,device,folder=None):
    import transformers
    from transformers import CLIPModel,CLIPProcessor
    from work.scripts.m4 import save
    key=hashlib.sha256((sha(work/'manifests/manifest.csv')+sha(work/'configs/m4.json')
                        +sha(Path(__file__))+sha(Path(__file__).with_name('features.py'))
                        +transformers.__version__+str(torch.__version__)+str(device)).encode()).hexdigest()
    cache=work/'cache/m4'/key
    cache.mkdir(parents=True,exist_ok=True)
    path=cache/'clip.npz'
    meta=cache/'metadata.json'
    if path.exists() and meta.exists() and read(meta)['sha']==sha(path):
        print('Reusing CLIP cache',flush=True)
        with np.load(path,allow_pickle=False) as z:
            return dict(z),read(meta)
    if folder and sha(Path(folder)/'pytorch_model.bin')!='a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f':
        raise ValueError('Expected official CLIP weights')
    source=folder or c['clip']
    kwargs={'local_files_only':True} if folder else {'revision':c['revision']}
    proc=CLIPProcessor.from_pretrained(source,use_fast=False,**kwargs)
    model=CLIPModel.from_pretrained(source,**kwargs).eval().requires_grad_(False).to(device)
    def embed(items):
        args=proc(images=[Image.fromarray(i) for i in items],return_tensors='pt').to(device)
        return F.normalize(model.get_image_features(**args),dim=1).cpu().numpy()
    prompts=[t.format(breed=b) for t in c['prompts'] for b in BREEDS]
    txt=proc(text=prompts,return_tensors='pt',padding=True).to(device)
    result={'text':F.normalize(model.get_text_features(**txt),dim=1).cpu().numpy().reshape(3,4,-1)}
    for name,images,_ in batches(train,val):
        part=cache/(name+'.npy')
        if not part.exists():
            print('CLIP',name,len(images),flush=True)
            values=np.concatenate([embed(images[i:i+8]) for i in range(0,len(images),8)])
            np.save(part,values)
        result[name]=np.load(part,allow_pickle=False)
    np.savez_compressed(path,**result)
    info=dict(sha=sha(path),ms=timed(lambda:embed([val[0][1]]),device),
              params=sum(p.numel() for p in model.parameters()),version=transformers.__version__,
              bytes=sum(p.numel()*p.element_size() for p in model.parameters()),device=str(device))
    save(meta,info)
    return result,info
