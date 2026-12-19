"""M2. Признаки вычисляются без обучения. Библиотечный HOG нужен только для сверки."""
import numpy as np
from PIL import Image

SX = np.array([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=float)


def sobel(gray):
    """Корреляция с двумя ядрами Собеля. Ось y растёт вниз."""
    a = np.asarray(gray, dtype=np.float64)
    if a.ndim != 2 or min(a.shape)<2 or not np.isfinite(a).all():
        raise ValueError("Expected finite 2D grayscale image")
    pad = np.pad(a,1,mode="reflect")
    gx,gy = np.zeros_like(a), np.zeros_like(a)
    for i,j in np.ndindex(3,3):
        part = pad[i:i+a.shape[0],j:j+a.shape[1]]
        gx += SX[i,j]*part
        gy += SX[j,i]*part
    return gx, gy, np.hypot(gx,gy), np.degrees(np.arctan2(gy,gx)) % 180


def votes(magnitude, angle):
    """Центры бинов 0,20,...,160°. Голос делится между соседями."""
    mag, deg = np.asarray(magnitude,float), np.asarray(angle,float)
    if mag.shape != deg.shape or not np.isfinite(deg).all() or not np.isfinite(mag).all() or (mag<0).any():
        raise ValueError("Expected matching finite angles and nonnegative magnitudes")
    pos = (deg % 180)/20
    lower = np.floor(pos).astype(int)
    fraction = pos - lower
    v = np.zeros((mag.size,9))
    idx = np.arange(mag.size)
    v[idx,lower.ravel()%9] = (mag*(1-fraction)).ravel()
    v[idx,(lower.ravel()+1)%9] += (mag*fraction).ravel()
    return v.reshape(mag.shape+(9,))


def cells(gray):
    if np.shape(gray) != (64,64):
        raise ValueError("HOG-lite requires 64x64")
    _,_,mag,angle = sobel(gray)
    return votes(mag,angle).reshape(8,8,8,8,9).sum(axis=(1,3))


def blocks(hist, eps=1e-5):
    h = np.asarray(hist,float)
    if h.shape != (8,8,9) or not np.isfinite(eps) or eps<=0:
        raise ValueError("Expected 8x8x9 histograms and epsilon > 0")
    # Порядок ячеек блока — слева направо, затем сверху вниз.
    b = np.concatenate((h[:-1,:-1],h[:-1,1:],h[1:,:-1],h[1:,1:]),axis=2)
    return b/np.sqrt((b*b).sum(axis=2,keepdims=True)+eps**2)


def hog_lite(gray, eps=1e-5):
    return blocks(cells(gray),eps).ravel()


def gray64(rgb):
    return np.asarray(Image.fromarray(rgb).convert("L").resize((64,64),Image.Resampling.BILINEAR))


def pixels(rgb):
    image = Image.fromarray(rgb).resize((16,16),Image.Resampling.BILINEAR)
    return np.asarray(image,dtype=np.float32).reshape(-1)/255


def distort(rgb, mask, name, level, image_id):
    """Воздействие в исходном разрешении, mask — исходный trimap."""
    import cv2
    from starter.protocol import stable_seed
    h,w=rgb.shape[:2]
    fg=(mask==1).astype(np.uint8)
    if fg.shape!=(h,w) or not fg.any():
        raise ValueError("Missing or inconsistent foreground")
    keep, seed = 1., ""
    if name=="clean":
        out=rgb
    elif name in ("shift","rotate"):
        matrix=np.array([[1.,0.,round(w*level/100)],[0.,1.,0.]]) if name=="shift" else (
            cv2.getRotationMatrix2D(((w-1)/2,(h-1)/2),level,1.))
        out=cv2.warpAffine(rgb,matrix,(w,h),flags=cv2.INTER_LINEAR,borderValue=(128,128,128))
        moved=cv2.warpAffine(fg,matrix,(w,h),flags=cv2.INTER_NEAREST,borderValue=0)
        keep=min(1.,float(moved.sum()/fg.sum()))
    elif name=="blur":
        out=cv2.GaussianBlur(rgb,(0,0),level*min(h,w)/64)
    elif name in ("brightness","noise"):
        a=rgb.astype(float)/255
        if name=="noise":
            seed=stable_seed(image_id,name,level)
            a+=np.random.default_rng(seed).normal(0,level,a.shape)
        else:
            a*=level
        out=np.rint(np.clip(a,0,1)*255).astype(np.uint8)
    elif name in ("gray_background","background_only"):
        out=rgb.copy()
        out[mask==2 if name=="gray_background" else mask!=2]=128
    else:
        raise ValueError(name)
    return out,keep,seed
