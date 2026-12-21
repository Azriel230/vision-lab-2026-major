"""Notebook interface: fixed control CNN seed 17, HOG retrieval, LR-ASPP."""
import numpy as np
from PIL import Image
from functools import lru_cache
from work.scripts.m3 import WORK,rows
from work.src.features import gray64,hog_lite
from work.src.retrieval import rank


def rgb(image):
    if isinstance(image,Image.Image):
        return np.array(image.convert('RGB'))
    x=np.asarray(image)
    if x.dtype!=np.uint8 or x.ndim!=3 or x.shape[2]!=3:
        raise ValueError("Expected PIL image or HWC uint8 RGB")
    return x


def location():
    for base,split in [(WORK,'test'),(WORK,'validation'),(WORK.parent/'reference/m9','validation')]:
        out=base/'results/m9'/split
        if (out/'hashes.json').exists():
            return base,out
    raise FileNotFoundError('Need pilot or reference')


def classify(image):
    import torch
    from work.src.cnn import SmallCNN
    from work.src.m4_models import tensor,BREEDS
    _,out=location()
    net=SmallCNN().eval()
    with np.load(out/'features.npz',allow_pickle=False) as a:
        net.load_state_dict({k:torch.tensor(a['cnn_'+k]) for k in net.state_dict()})
    with torch.inference_mode():
        p=net(tensor([rgb(image)])).softmax(1)[0]
    return dict(method='SmallCNN plain 17',breed=BREEDS[int(p.argmax())],probabilities=dict(zip(BREEDS,p.tolist())),
                limitation='Четыре породы, нет отказа для чужого класса, вероятности не калиброваны.')


def retrieve(image,k=5):
    base,out=location()
    items=[r for r in rows(base/'manifests/manifest.csv') if r['split']=='train']
    with np.load(out/'atlas.npz',allow_pickle=False) as a:
        ids=rank(hog_lite(gray64(rgb(image)))[None],a['HOG-lite_gallery'],['query'],
                 [r['image_id'] for r in items],k)[0]
    return dict(method='HOG-lite · cosine',neighbors=ids,
                limitation='Галерея train. Анонимный запрос может совпасть с собой. Нулевой вектор не ранжируется.')


@lru_cache(maxsize=1)
def localizer():
    from work.src.m5_model import Localizer
    return Localizer()


def localize(image):
    return localizer().localize(rgb(image))

