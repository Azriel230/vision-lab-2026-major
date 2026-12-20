"""M6: scaled dot-product attention in NumPy. Layout: B, heads, tokens, channels."""
import numpy as np


def patchify(images, patch=8):
    """NCHW -> B,N,C*p*p. Raster scan of patches, CHW inside each patch."""
    x = np.asarray(images)
    if x.ndim != 4 or min(x.shape) < 1 or not isinstance(patch, int) or patch < 1:
        raise ValueError("Expected NCHW and a positive integer patch size")
    b,c,h,w = x.shape
    if h % patch or w % patch:
        raise ValueError("Image dimensions must be multiples of patch size")
    cells = x.reshape(b,c,h//patch,patch,w//patch,patch)
    return cells.transpose(0,2,4,1,3,5).reshape(b,-1,c*patch*patch)


def softmax(x):
    x = np.asarray(x)
    if not x.size or not np.isfinite(x).all():
        raise ValueError("Empty or nonfinite logits")
    z = np.exp(x-x.max(axis=-1,keepdims=True))
    return z/z.sum(axis=-1,keepdims=True)


def attention(q,k,v):
    """No mask, no dropout. Return output and the row-stochastic attention map."""
    q,k,v = [np.asarray(a) for a in (q,k,v)]
    if (q.ndim<2 or k.ndim!=q.ndim or v.ndim!=q.ndim or
            not (q.shape[:-2]==k.shape[:-2]==v.shape[:-2]) or
            q.shape[-1]!=k.shape[-1] or k.shape[-2]!=v.shape[-2] or
            not all(a.size and np.isfinite(a).all() for a in (q,k,v))):
        raise ValueError("Invalid attention dimensions or values")
    scores = (q @ k.swapaxes(-1,-2)) / (q.shape[-1]**.5)
    weights = softmax(scores)
    return weights @ v, weights


def positions(side=8,width=64):
    """Separable 2D sinusoidal encoding. Row followed by column."""
    if width<4 or width%4 or side<1:
        raise ValueError("Width must be divisible by 4")
    y,x = np.indices((side,side))
    def encode(coord):
        phase = coord.reshape(-1,1)*10000.**(-np.arange(width//4)/(width//4))
        return np.stack((np.sin(phase),np.cos(phase)),axis=-1).reshape(side*side,-1)
    return np.concatenate([encode(y),encode(x)],axis=-1).astype(np.float32)[None]


def projectors(seed,features=192,width=64):
    rng = np.random.default_rng(seed)
    def draw(n):
        return (rng.normal(size=(n,width))/np.sqrt(n)).astype(np.float32)
    return {k:draw(features if k=='embed' else width) for k in ('embed','Q','K','V','O')}


def multihead(x,w,heads=4):
    b,n,d = x.shape
    if heads<=0 or d%heads:
        raise ValueError("Incompatible number of heads")
    def split(k):
        return (x @ w[k]).reshape(b,n,heads,d//heads).transpose(0,2,1,3)
    q,k,v = [split(t) for t in 'QKV']
    y,a = attention(q,k,v)
    concat = y.transpose(0,2,1,3).reshape(b,n,d)
    return concat @ w['O'],a


def memory(patch=8,side=64,heads=4,batch=1,cls=False):
    if min(patch,side,heads,batch)<1 or side%patch:
        raise ValueError("Invalid dimensions")
    n = (side//patch)**2+int(cls)
    count = batch*heads*n*n
    return dict(patch=patch,tokens=n,per_head=n*n,entries=count,bytes_fp32=count*4)

