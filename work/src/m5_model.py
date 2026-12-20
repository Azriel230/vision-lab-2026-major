"""M5 inference. Loading the pretrained segmentation weights is explicit."""
from pathlib import Path
from time import perf_counter
from statistics import median
import platform
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
import torchvision
from torchvision.models.segmentation import (lraspp_mobilenet_v3_large,
                                              LRASPP_MobileNet_V3_Large_Weights)
from work.src.localization import bbox,shift,trimap
from work.scripts.m2 import sha

WEIGHTS=LRASPP_MobileNet_V3_Large_Weights.COCO_WITH_VOC_LABELS_V1


def decode(logits,size,categories):
    if logits.ndim!=4 or logits.shape[:2]!=(1,len(categories)):
        raise ValueError('Expected one [1,C,H,W] output')
    cat,dog=[categories.index(k) for k in ('cat','dog')]
    z=F.interpolate(logits,size=size,mode='bilinear',align_corners=False)[0]
    label=z.argmax(0)
    fg=(label==cat)|(label==dog)
    prob=z.softmax(0)
    return fg.cpu().numpy(),(prob[cat]+prob[dog])[fg].cpu().numpy()


class Localizer:
    def __init__(self,device='cpu'):
        self.device=device
        self.model=lraspp_mobilenet_v3_large(weights=WEIGHTS).to(device).eval().requires_grad_(False)
        self.transform=WEIGHTS.transforms()
        self.categories=WEIGHTS.meta['categories']

    @torch.inference_mode()
    def predict(self,rgb):
        image=Image.fromarray(rgb).convert('RGB')
        x=self.transform(image).unsqueeze(0).to(self.device)
        return decode(self.model(x)['out'],rgb.shape[:2],self.categories)

    def localize(self,image):
        """Input RGB array or PIL image. Returns at most one union box."""
        mask,prob=self.predict(np.asarray(image))
        return dict(mask=mask,box=bbox(mask),confidence=float(prob.mean(dtype=np.float64)) if prob.size else None,
                    method='LR-ASPP MobileNetV3 Large',limitation='Union of cats and dogs, no breed or instance IDs')


def sample(root,row):
    if row['split']!='validation':
        raise ValueError('Only validation in M5')
    for name in ['image','mask']:
        if sha(root/row[name+'_path'])!=row[name+'_sha256']:
            raise ValueError('Input changed: '+row['image_id'])
    with Image.open(root/row['image_path']) as im,Image.open(root/row['mask_path']) as raw:
        rgb,gt=np.array(im.convert('RGB')),trimap(np.asarray(raw))
    if gt.shape!=rgb.shape[:2] or not (gt==1).any():
        raise ValueError('Invalid GT')
    return rgb,gt


def infer(work,selected,device):
    torch.set_num_threads(min(4,torch.get_num_threads()))
    torch.manual_seed(17)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    model=Localizer(device)
    root=work/'data/oxford-iiit-pet'
    example=sample(root,selected[0])[0]
    times=[]
    for i in range(25):
        if device=='cuda':
            torch.cuda.synchronize()
        start=perf_counter()
        model.localize(example)
        if device=='cuda':
            torch.cuda.synchronize()
        if i>=5:
            times.append(1000*(perf_counter()-start))
    data={}
    images={}
    for i,r in enumerate(selected):
        rgb,gt=sample(root,r)
        images[r['image_id']]=rgb
        data[f'g{i}']=gt
        for level in (0,5,10):
            dx=round(rgb.shape[1]*level/100)
            mask,prob=model.predict(shift(rgb,dx,128) if dx else rgb)
            data[f'p{i}_{level}']=mask
            if level==0:
                data[f'confidence{i}']=prob
        print(i+1,r['image_id'],flush=True)
    path=Path(torch.hub.get_dir())/'checkpoints'/WEIGHTS.url.split('/')[-1]
    return data,images,dict(weights=str(WEIGHTS),categories=model.categories,url=WEIGHTS.url,
               sha256=sha(path),bytes=path.stat().st_size,parameters=sum(p.numel() for p in model.model.parameters()),
               preprocessing=str(model.transform),inference_ms=median(times),device=device,
               hardware=torch.cuda.get_device_name(0) if device=='cuda' else platform.machine(),
               torch=str(torch.__version__),torchvision=str(torchvision.__version__),
               numpy=np.__version__,python=platform.python_version(),platform=platform.platform())

