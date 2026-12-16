"""
Misc functions used by the migrated HGTTR-compatible gaze path.
"""

import io

import torch
from PIL import Image


def to_numpy(tensor):
    if torch.is_tensor(tensor):
        return tensor.cpu().numpy()
    if type(tensor).__module__ != "numpy":
        raise ValueError(f"Cannot convert {type(tensor)} to numpy array")
    return tensor


def to_torch(ndarray):
    if type(ndarray).__module__ == "numpy":
        return torch.from_numpy(ndarray)
    if not torch.is_tensor(ndarray):
        raise ValueError(f"Cannot convert {type(ndarray)} to torch tensor")
    return ndarray


def unnorm(img, mean=None, std=None):
    if mean is None:
        mean = [0.485, 0.456, 0.406]
    if std is None:
        std = [0.229, 0.224, 0.225]
    std = torch.tensor(std, device=img.device).reshape(3, 1, 1)
    mean = torch.tensor(mean, device=img.device).reshape(3, 1, 1)
    return img * std + mean


def get_annotations():
    return {
        0: "face",
    }


def fig2img(fig):
    buf = io.BytesIO()
    fig.savefig(buf)
    buf.seek(0)
    img = Image.open(buf)
    return img
