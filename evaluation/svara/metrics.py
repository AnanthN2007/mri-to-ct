"""
metrics.py - image and segmentation metrics.

mae / psnr / ssim follow the official SynthRAD2023 code
(github.com/SynthRAD2023/metrics, functions/image_metrics.py): inside the body
mask, dynamic range [-1024, 3000] HU, SSIM window 7, 3-voxel border left out.
"""
import numpy as np
from scipy import ndimage as ndi
from skimage.metrics import structural_similarity

LO, HI = -1024.0, 3000.0
BONE = 250.0        # HU threshold for bone
AIR = -200.0        # HU threshold for air


def mae(gt, pred, mask):
    return float(np.abs(gt[mask] - pred[mask]).mean(dtype=np.float64))


def psnr(gt, pred, mask):
    d = np.clip(gt[mask], LO, HI).astype(np.float64) - np.clip(pred[mask], LO, HI)
    return float(10 * np.log10((HI - LO) ** 2 / np.mean(d ** 2)))


def ssim(gt, pred, mask):
    g = np.where(mask, np.clip(gt, LO, HI), LO) - LO
    p = np.where(mask, np.clip(pred, LO, HI), LO) - LO
    _, m = structural_similarity(g, p, data_range=HI - LO, full=True)
    s = (slice(3, -3),) * 3
    return float(m[s][mask[s]].mean(dtype=np.float64))


def dice(a, b):
    n = a.sum() + b.sum()
    return float(2.0 * np.logical_and(a, b).sum() / n) if n else float("nan")


def image_metrics(gt, pred, mask):
    bone, air = mask & (gt > BONE), mask & (gt < AIR)
    soft = mask & ~bone & ~air
    d = pred - gt
    part = lambda m, f: float(f(d[m]).mean(dtype=np.float64)) if m.any() else float("nan")
    return {
        "mae_hu": mae(gt, pred, mask), "psnr_db": psnr(gt, pred, mask), "ssim": ssim(gt, pred, mask),
        "me_hu": part(mask, lambda v: v),
        "mae_bone_hu": part(bone, np.abs), "me_bone_hu": part(bone, lambda v: v),
        "mae_soft_hu": part(soft, np.abs), "mae_air_hu": part(air, np.abs),
        "bone_dice": dice(bone, mask & (pred > BONE)),
    }


def hd95(a, b, spacing):
    """Symmetric 95th-percentile surface distance in mm: max of the two directions."""
    if not a.any() or not b.any():
        return float("nan")
    idx = np.argwhere(a | b)
    lo, hi = np.maximum(idx.min(0) - 1, 0), idx.max(0) + 2
    s = tuple(slice(l, h) for l, h in zip(lo, hi))
    a, b = np.pad(a[s], 1), np.pad(b[s], 1)
    sa, sb = a & ~ndi.binary_erosion(a), b & ~ndi.binary_erosion(b)
    da = ndi.distance_transform_edt(~sa, sampling=spacing)
    db = ndi.distance_transform_edt(~sb, sampling=spacing)
    return float(max(np.percentile(db[sa], 95), np.percentile(da[sb], 95)))
