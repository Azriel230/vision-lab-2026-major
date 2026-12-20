"""Geometry and single-class detection. Boxes are half-open (x1,y1,x2,y2)."""
import math
import numpy as np


def box(values):
    x,y,u,v=map(float,values)
    if not all(map(math.isfinite,(x,y,u,v))) or u<x or v<y:
        raise ValueError('Invalid box')
    return x,y,u,v


def iou(a,b):
    x,y,u,v=box(a)
    X,Y,U,V=box(b)
    overlap=max(0,min(u,U)-max(x,X))*max(0,min(v,V)-max(y,Y))
    union=(u-x)*(v-y)+(U-X)*(V-Y)-overlap
    return overlap/union if union else 0.


def nms(boxes,scores,threshold=.5):
    """Greedy NMS. Suppress strictly above the threshold. Tie by input index."""
    boxes=[box(b) for b in boxes]
    if len(boxes)!=len(scores) or not 0<=threshold<=1 or not all(map(math.isfinite,scores)):
        raise ValueError('Invalid NMS input')
    kept=[]
    for i in sorted(range(len(boxes)),key=lambda j:(-float(scores[j]),j)):
        if all(iou(boxes[i],boxes[j])<=threshold for j in kept):
            kept.append(i)
    return kept


def ap50(gt,predictions):
    """Dicts id -> list of boxes, id -> list of (score, box). All IDs share one ranking."""
    targets={k:[box(v) for v in group] for k,group in gt.items()}
    count=sum(map(len,targets.values()))
    order=[]
    for key,items in predictions.items():
        for i,(score,coords) in enumerate(items):
            if not math.isfinite(score):
                raise ValueError('Invalid confidence')
            order.append((-float(score),key,i,box(coords)))
    used=set()
    tp=0
    trace=[]
    for rank,(neg,key,index,b) in enumerate(sorted(order),1):
        free=[(iou(b,t),-j) for j,t in enumerate(targets.get(key,[])) if (key,j) not in used]
        overlap,idx=max(free,default=(0,0))
        hit=overlap>=.5
        if hit:
            used.add((key,-idx))
            tp+=1
        trace.append(dict(image_id=key,index=index,confidence=-neg,matched=-idx if hit else None,
                          tp=int(hit),precision=tp/rank,recall=tp/count if count else 0.))
    envelope=0.
    for r in reversed(trace):
        envelope=max(envelope,r['precision'])
        r['envelope']=envelope
    area=sum(r['envelope'] for r in trace if r['tp'])/count if count else 0.
    return dict(ap=area,n_gt=count,tp=tp,fp=len(trace)-tp,fn=count-tp,trace=trace)


def binary(mask):
    a=np.asarray(mask)
    if a.ndim!=2 or not np.isin(a,[0,1]).all():
        raise ValueError('Expected 2D binary mask')
    return a.astype(bool,copy=False)


def bbox(mask):
    y,x=np.nonzero(binary(mask))
    if not len(x):
        return None
    return [int(x.min()),int(y.min()),int(x.max())+1,int(y.max())+1]


def trimap(raw):
    a=np.asarray(raw)
    if a.ndim!=2 or not np.isin(a,[1,2,3]).all():
        raise ValueError('Expected Oxford trimap')
    return np.where(a==3,255,a==1).astype(np.uint8)


def mask_scores(pred,gt):
    p=binary(pred)
    g=np.asarray(gt)
    if g.shape!=p.shape or not np.isin(g,[0,1,255]).all():
        raise ValueError('Invalid mask or shape')
    valid=g!=255
    if not valid.any():
        raise ValueError('No valid pixels')
    target=g==1
    tp=int((p&target).sum())
    fp=int((p&valid&~target).sum())
    fn=int((~p&target).sum())
    n=int(valid.sum())
    # Empty union convention for agreement: no foreground evidence, IoU=0.
    return dict(iou=tp/max(tp+fp+fn,1),accuracy=(n-fp-fn)/n,
                tp=tp,fp=fp,fn=fn,valid=n)


def shift(a,dx,fill):
    if not isinstance(dx,(int,np.integer)) or dx<0 or dx>=a.shape[1]:
        raise ValueError('Expected 0 <= dx < width')
    out=np.full_like(a,fill)
    out[:,dx:]=a[:,:a.shape[1]-dx]
    return out


def paired(clean,moved,gt,dx):
    if clean.shape!=gt.shape or moved.shape!=gt.shape:
        raise ValueError('Shape mismatch')
    truth=shift(gt,dx,255)
    valid=truth!=255
    ref=shift(clean,dx,False)
    equiv=mask_scores(moved,np.where(valid,ref,255))
    quality=mask_scores(moved,truth)
    before=mask_scores(ref,truth)
    retained=float((truth==1).sum()/max(1,int((gt==1).sum())))
    return dict(dx=dx,retained=retained,eligible=int(retained>=.9),valid=quality['valid'],
                agreement=equiv['iou'],quality=quality['iou'],transported=before['iou'],
                delta_pp=100*(quality['iou']-before['iou']),accuracy=quality['accuracy'])


def nms_demo():
    # Synthetic copies of one reference box. Never used to inflate detector AP.
    boxes=[[20,20,80,80],[23,22,83,82],[14,14,86,86],[75,20,135,80],[76,20,136,80]]
    scores=[.95,.90,.85,.80,.80]
    return dict(boxes=boxes,scores=scores,kept=nms(boxes,scores,.5))

