"""Aggregate by image, keeping both full and paired geometry cohorts."""
from hashlib import sha256
from statistics import mean
import numpy as np
from work.src.localization import bbox,mask_scores,ap50,iou,paired,nms_demo

METHODS=['LR-ASPP','full-frame']


def summarize(selected,data,info):
    clean=[]
    shifts=[]
    atlas=[]
    targets={}
    predictions={m:{} for m in METHODS}
    for i,row in enumerate(selected):
        key=row['image_id']
        gt=data[f'g{i}']
        gt_box=bbox(gt==1)
        if gt_box is None:
            raise ValueError('Empty ground truth')
        targets[key]=[gt_box]
        fg=data[f'p{i}_0']
        prob=data[f'confidence{i}']
        if prob.shape!=(int(fg.sum()),) or not ((prob>=0)&(prob<=1.000001)).all():
            raise ValueError('Invalid confidence vector')
        meta=dict(image_id=key,source_id=row['source_id'],split='validation',breed=row['class_name'])
        for m in METHODS:
            base=m=='full-frame'
            pred=np.ones_like(fg,bool) if base else fg
            b=bbox(pred)
            score=1. if base else float(prob.mean(dtype=np.float64)) if prob.size else None
            predictions[m][key]=[(score,b)] if b else []
            s=mask_scores(pred,gt)
            clean.append(dict(**meta,method=m,height=gt.shape[0],width=gt.shape[1],
                animal_fraction=float((gt==1).sum()/s['valid']),gt_box=gt_box,box=b,
                box_iou=iou(gt_box,b) if b else 0.,confidence=score,**s))
            for level in (5,10):
                dx=round(gt.shape[1]*level/100)
                moved=pred if base else data[f'p{i}_{level}']
                shifts.append(dict(**meta,method=m,level=level,**paired(pred,moved,gt,dx)))
    stats={}
    def emit(group,m,level,name,value,scope):
        ids=sorted(r['image_id'] for r in group)
        atlas.append(dict(run_id='M5-'+m,method=m,seed=17,split='validation',
                subset_hash=sha256('\n'.join(ids).encode()).hexdigest(),
                transform='shift' if level else 'clean',level=level,metric=name,value=value,
                n_sources=len({r['source_id'] for r in group}),train_steps=0,train_seconds=0,
                inference_ms=info['inference_ms'] if m==METHODS[0] else 'NA',
                notes=f'{scope}, n_images={len(ids)}, binary animal'))
    for m in METHODS:
        group=[r for r in clean if r['method']==m]
        ap=ap50(targets,predictions[m])
        stats[m]={k:mean(r[k] for r in group) for k in ('iou','accuracy','box_iou')}
        stats[m].update(detection=ap,empty=sum(r['box'] is None for r in group))
        for k in ('iou','accuracy','box_iou','ap50'):
            emit(group,m,0,k,ap['ap'] if k=='ap50' else stats[m][k],'full')
    geometry=[]
    for level in (5,10):
        for m in METHODS:
            for scope in ('eligible','full'):
                group=[r for r in shifts if r['method']==m and r['level']==level
                       and (scope=='full' or r['eligible'])]
                entry=dict(method=m,level=level,scope=scope,n=len(group),
                           excluded=sum(1-r['eligible'] for r in shifts if r['method']==m and r['level']==level)/len(selected))
                for k in ('agreement','quality','transported','delta_pp','accuracy'):
                    entry[k]=mean(r[k] for r in group) if group else None
                    if group:
                        emit(group,m,level,k,entry[k],scope)
                geometry.append(entry)
    examples=[min([r for r in clean if r['breed']==breed and r['method']==METHODS[0]],
                  key=lambda r:(r['iou'],r['image_id']))['image_id']
              for breed in dict.fromkeys(r['class_name'] for r in selected)]
    return dict(clean=stats,geometry=geometry,examples=examples),clean,shifts,nms_demo(),atlas

