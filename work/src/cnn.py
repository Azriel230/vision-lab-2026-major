"""M1. Учебная корреляция, проверки переноса и компактная CNN."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def correlate2d(image, kernel, mode="valid"):
    x, k = (np.asarray(a, dtype=np.float64) for a in (image, kernel))
    if (x.ndim != 2 or not x.size or k.ndim != 2 or k.shape[0] != k.shape[1]
            or k.shape[0] % 2 == 0 or mode not in ("valid", "same")):
        raise ValueError("Expected 2D image, odd square kernel and valid/same")
    width = k.shape[0]
    if mode == "same":
        x = np.pad(x, width // 2, mode="constant")
    if min(x.shape) < width:
        raise ValueError("Kernel larger than valid input")
    out = np.empty((x.shape[0] - width + 1, x.shape[1] - width + 1))
    for i, j in np.ndindex(out.shape):
        out[i, j] = (x[i:i+width, j:j+width] * k).sum()
    return out


def translate(array, dx, fill=0):
    """Сдвиг по ширине, ось 1 для HW и HWC. Без циклического переноса."""
    if not isinstance(dx, (int, np.integer)):
        raise ValueError("Integer pixel offset required")
    w = array.shape[1]
    result = np.full_like(array, fill)
    if abs(dx) < w:
        result[:, max(dx, 0):min(w, w+dx)] = array[:, max(-dx, 0):min(w, w-dx)]
    return result


def spatial_checks():
    x = np.arange(1, 18*18+1, dtype=float).reshape(18, 18)
    k = np.array([[0, 1, 0], [1, 2, 1], [0, 1, 0]], dtype=float)
    def conv(a, stride):
        if stride == 1:
            return correlate2d(a, k, "same")
        return F.conv2d(torch.tensor(a)[None,None], torch.tensor(k)[None,None],
                        stride=stride, padding=1)[0,0].numpy()

    stats = []
    for stride, dx, dy in [(1,1,1), (2,2,1), (2,1,0), (2,1,1)]:
        error = abs(conv(translate(x, dx), stride) - translate(conv(x, stride), dy))
        inner = np.zeros_like(error, dtype=bool)
        inner[2:-2, 2:-2] = True
        stats.append(dict(stride=stride, input_dx=dx, output_dx=dy,
                          inner_max=float(error[inner].max()), edge_max=float(error[~inner].max())))
    pulse = torch.tensor([[[[0., 1., 0., 0.], [0., 0., 0., 0.]]]])
    before = F.max_pool2d(pulse, 2).flatten().tolist()
    after = F.max_pool2d(F.pad(pulse[..., :-1], (1, 0)), 2).flatten().tolist()
    return {"translation": stats, "pool": [before, after]}


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for a, b in [(3, 8), (8, 16), (16, 32)]:
            layers.extend([nn.Conv2d(a, b, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)])
        self.encoder = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.head = nn.Linear(32, 4)

    def forward(self, x):
        return self.head(self.encoder(x))
