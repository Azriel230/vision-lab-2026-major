"""Secondary atlas: same 5 queries per breed for all methods, full train gallery."""
import numpy as np
from work.src.retrieval import unit,macro,diagnostics,rank
from work.src.m2_metrics import CONDITIONS
from work.src.m9_stats import require

METHODS=['pixels16','HOG-lite','supervised','contrastive','clip','random','constant']
VIEWS=CONDITIONS+[('gray_background',0),('background_only',0)]


def subset(items):
    return [r for k in range(4) for r in sorted([r for r in items if int(r['class_id'])==k],
                                               key=lambda r:r['image_id'])[:5]]


def prepare_clip(c,folder):
    from transformers import CLIPModel,CLIPProcessor
    from work.scripts.m2 import sha
    if folder:
        from pathlib import Path
        require(sha(Path(folder)/'pytorch_model.bin')=='a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f','CLIP hash')
    source=folder or 'openai/clip-vit-base-patch32'
    kw={'local_files_only':True} if folder else {'revision':c['clip_revision']}
    proc=CLIPProcessor.from_pretrained(source,use_fast=False,**kw)
    clip=CLIPModel.from_pretrained(source,**kw).eval().requires_grad_(False)
    return clip,proc


def extract(work,train,queries,net,c,folder,prepared=None):
    import torch
    from sklearn.pipeline import make_pipeline
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from work.src.m4_models import tensor,timed,batches,SmallCNN,BREEDS
    from work.src.features import pixels,gray64,hog_lite
    from work.scripts.m2 import sha
    from transformers import CLIPModel,CLIPProcessor
    from PIL import Image
    torch.manual_seed(17)
    random=SmallCNN().encoder.eval()
    contrast=SmallCNN().encoder.eval()
    with np.load(work/'configs/m9_encoder.npz',allow_pickle=False) as f:
        contrast.load_state_dict({k:torch.tensor(v) for k,v in f.items()})
    clip,proc=prepared or prepare_clip(c,folder)
    prompts=['a photo of a '+b for b in BREEDS]
    def encode(name,images):
        if name=='clip':
            return np.concatenate([clip.get_image_features(**proc(images=[Image.fromarray(x) for x in images[i:i+8]],
                return_tensors='pt')).numpy() for i in range(0,len(images),8)])
        if name=='constant':
            return np.ones((len(images),32))
        if name in ('pixels16','HOG-lite'):
            return np.stack([pixels(x) if name=='pixels16' else hog_lite(gray64(x)) for x in images])
        model={'supervised':net.encoder,'contrastive':contrast,'random':random}[name]
        return torch.cat([model(b) for b in tensor(images).split(32)]).numpy()
    features={}
    with torch.inference_mode():
        text=clip.get_text_features(**proc(text=prompts,return_tensors='pt',padding=True)).numpy()
        ms={m:timed(lambda:encode(m,[train[0][1]]),'cpu') for m in METHODS}
        for key,images,keep in batches(train,queries):
            if keep is not None:
                features['keep_'+key]=keep
            for m in METHODS:
                features[m+'_'+key]=encode(m,images)
        y=np.array([int(r['class_id']) for r,_,_ in train])
        for m in METHODS:
            if m in c['atlas_C']:
                probe=make_pipeline(StandardScaler(),LogisticRegression(C=c['atlas_C'][m],max_iter=2000,random_state=17))
                probe.fit(features[m+'_gallery'],y)
            for i in range(len(VIEWS)):
                z=features[m+'_v'+str(i)]
                if m=='clip':
                    p=(unit(z)[0]@unit(text)[0].T).argmax(1)
                elif m=='supervised':
                    p=net.head(torch.tensor(z)).argmax(1).numpy()
                elif m=='constant':
                    p=np.zeros(len(z),int)
                else:
                    p=probe.predict(z)
                features[m+'_p'+str(i)]=p
    return features,ms


def atlas(f,train,queries):
    y=np.array([int(r['class_id']) for r in queries])
    ids=[r['image_id'] for r in queries]
    truth={r['image_id']:int(r['class_id']) for r in train}
    require(len(ids)==20 and len(truth)==120 and not set(ids)&set(truth),'Atlas IDs')
    results=[]
    for m in METHODS:
        for i,(t,l) in enumerate(VIEWS):
            key=str(i)
            z=f[m+'_v'+key]
            p=f[m+'_p'+key]
            keep=f['keep_v'+key]
            require(p.shape==(20,) and np.isin(p,range(4)).all() and keep.shape==(20,),'Atlas shape')
            clean=f[m+'_p0']
            nbr=rank(z,f[m+'_gallery'],ids,list(truth))
            prec=np.array([sum(truth[j]==y[k] for j in js)/5 for k,js in enumerate(nbr)])
            for scope,mask in [('eligible',keep>=.9),('full',np.ones(len(y),bool))]:
                yy=y[mask]
                if not len(yy):
                    continue
                diag=diagnostics(f[m+'_v0'][mask],z[mask])
                cm=np.zeros((4,4),int)
                np.add.at(cm,(yy,p[mask]),1)
                valid=t!='background_only' and len(set(yy))==4
                ba=macro(yy,p[mask]==yy) if valid else None
                results.append(dict(method=m,split=queries[0]['split'],transform=t,level=l,scope=scope,
                    n=len(yy),sources=len({r['source_id'] for k,r in enumerate(queries) if mask[k]}),
                    ba=ba,delta=100*(ba-macro(yy,clean[mask]==yy)) if valid else None,
                    p5=macro(yy,prec[mask]) if valid else None,hit5=macro(yy,prec[mask]>0) if valid else None,
                    matrix=cm.tolist() if valid else None,changes=int((p[mask]!=clean[mask]).sum()),
                    counts=np.bincount(p[mask],minlength=4).tolist(),**diag))
    return results

