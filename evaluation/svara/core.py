"""
core.py - case lists, preprocessing, inference and geometry-correct saving.

The preprocessing is the same as scripts/preprocess.py (RAS, z-score inside the
mask, clip +-3 SD, 256x256 bilinear) with one difference: every slice that touches
the mask is kept, and each prediction goes back to the slice it came from. The
volume is then turned back to the scan's own orientation and saved with its affine.
"""
import os
import random
import sys
import zlib

import cv2
import nibabel as nib
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C
from svara import nets

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SIZE = 256
HU_MIN, HU_MAX = -1000.0, 2000.0


# ── case lists and split ─────────────────────────────────────────────────────
def _cases(folder, files):
    if not os.path.isdir(folder):
        raise SystemExit(f"Folder not found: {folder}\nFix the path in config.py")
    return sorted(d for d in os.listdir(folder)
                  if all(os.path.exists(f"{folder}/{d}/{f}") for f in files))


def train_cases():
    return _cases(C.TASK1, ["mr.nii.gz", "ct.nii.gz", "mask.nii.gz"])


def val_cases():
    return _cases(C.TASK1_VAL, ["mr.nii.gz", "mask.nii.gz"])


def split():
    """train / monitor / test36, by patient.

    test36 is the same list dice_eval.py --mode crossval has always used
    (seed 42, first 20 %), so old and new Dice numbers cover the same patients.
    """
    ids = train_cases()
    order = list(ids)
    random.Random(42).shuffle(order)
    n_test = max(1, int(len(order) * 0.2))
    test, rest = sorted(order[:n_test]), sorted(order[n_test:])
    order = list(rest)
    random.Random(43).shuffle(order)
    n_mon = max(1, int(round(len(order) * 0.1)))
    monitor = sorted(order[:n_mon])
    return {"train": sorted(set(rest) - set(monitor)), "monitor": monitor, "test36": test}


def centre(case):
    return case[2]          # 1BA001 -> A


def per_centre(cases, n):
    out = []
    for c in sorted({centre(x) for x in cases}):
        out += [x for x in cases if centre(x) == c][:n]
    return out


def case_dir(case, split_name):
    return f"{C.TASK1_VAL if split_name == 'val' else C.TASK1}/{case}"


def cases_for(split_name):
    return val_cases() if split_name == "val" else split()["test36"]


# ── loading ──────────────────────────────────────────────────────────────────
def _ras(path):
    return nib.as_closest_canonical(nib.load(path)).get_fdata(dtype=np.float32)


def load_case(folder, with_ct=False):
    """Returns RAS arrays: mri in [-1,1], mask (bool), ct in HU (or None), and the MR image."""
    ref = nib.load(f"{folder}/mr.nii.gz")
    mri = _ras(f"{folder}/mr.nii.gz")
    mask = _ras(f"{folder}/mask.nii.gz") > 0.5
    vox = mri[mask]
    mri = (mri - vox.mean()) / (vox.std() + 1e-8)
    mri = np.clip(mri, -3.0, 3.0) / 3.0
    mri = np.where(mask, mri, -1.0).astype(np.float32)
    ct = None
    if with_ct:
        ct = _ras(f"{folder}/ct.nii.gz")
        if ct.shape != mri.shape:
            raise ValueError(f"{folder}: CT {ct.shape} and MR {mri.shape} differ in shape")
    return {"mri": mri, "mask": mask, "ct": ct, "ref": ref}


def to_hu(x):
    return (x + 1.0) * 0.5 * (HU_MAX - HU_MIN) + HU_MIN


def from_hu(x):
    return (np.clip(x, HU_MIN, HU_MAX) - HU_MIN) / (HU_MAX - HU_MIN) * 2.0 - 1.0


def down(vol, zs):
    """(X, Y, Z) -> (len(zs), 256, 256)"""
    return np.stack([cv2.resize(vol[:, :, z], (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
                     for z in zs]).astype(np.float32)


def rebuild(pred, zs, mask):
    """(N, 256, 256) in [-1,1] -> HU volume in RAS, -1000 outside the mask."""
    x, y, _ = mask.shape
    hu = np.full(mask.shape, HU_MIN, np.float32)
    for p, z in zip(pred, zs):
        hu[:, :, z] = to_hu(cv2.resize(p, (y, x), interpolation=cv2.INTER_LINEAR))
    hu[~mask] = HU_MIN
    return hu


def ras_to_native(vol, ref):
    o = nib.orientations
    t = o.ornt_transform(o.axcodes2ornt("RAS"), o.io_orientation(ref.affine))
    return o.apply_orientation(vol, t)


def save_like(vol_ras, ref, path, dtype=np.int16):
    native = ras_to_native(vol_ras, ref)
    if tuple(native.shape) != tuple(ref.shape[:3]):
        raise ValueError(f"shape {native.shape} does not match the MR {ref.shape}")
    if np.issubdtype(dtype, np.integer):
        native = np.rint(native)
    img = nib.Nifti1Image(native.astype(dtype), ref.affine)
    img.header.set_xyzt_units("mm")
    img.set_qform(ref.affine, int(ref.header["qform_code"]) or 1)
    img.set_sform(ref.affine, int(ref.header["sform_code"]) or 1)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path.replace(".nii.gz", ".part.nii.gz")
    nib.save(img, tmp)
    os.replace(tmp, path)       # an interrupted run never leaves a half-written file


def sct_path(tag, split_name, method, case):
    return f"{C.volume_dir(tag, split_name, method)}/sct_{case}.nii.gz"


# ── models ───────────────────────────────────────────────────────────────────
KEYS = {"pix2pix": "gen", "cyclegan": "G_MRI2CT", "diffusion": "ema"}


def new_net(model):
    return {"pix2pix": nets.Pix2PixGenerator, "cyclegan": nets.ResNetGenerator,
            "diffusion": nets.ConditionalUNet}[model]()


def load_net(model, path):
    if not os.path.exists(path):
        raise SystemExit(f"Checkpoint not found for {model}: {path}\nFix the path in config.py")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if KEYS[model] not in ck:
        raise SystemExit(f"{path} has keys {list(ck)[:8]}, expected '{KEYS[model]}' for {model}")
    net = new_net(model)
    net.load_state_dict(ck[KEYS[model]], strict=True)
    epoch = ck.get("epoch", -1)
    if model == "diffusion":
        epoch += 1              # the diffusion trainer stores a 0-based epoch
    return net.to(DEVICE).eval(), int(epoch)


class Schedule:
    """Cosine schedule, identical to scripts/diffusion.py."""
    def __init__(self, T=1000):
        x = torch.linspace(0, T, T + 1)
        ab = torch.cos(((x / T) + 0.008) / 1.008 * np.pi / 2) ** 2
        ab = ab / ab[0]
        betas = torch.clamp(1 - ab[1:] / ab[:-1], 0.0001, 0.9999)
        self.T = T
        self.alpha_bar = torch.cumprod(1.0 - betas, dim=0).to(DEVICE)


def ddim(net, cond, noise, steps, sched, amp=False):
    """Deterministic DDIM, same update as scripts/diffusion.py; the noise is passed in."""
    x = noise
    ts = torch.linspace(sched.T - 1, 0, steps, dtype=torch.long).tolist()
    for i, t in enumerate(ts):
        tb = torch.full((x.shape[0],), t, device=x.device, dtype=torch.long)
        with torch.autocast(DEVICE, enabled=amp and DEVICE == "cuda"):
            eps = net(x, tb, cond)
        eps = eps.float()
        ab = sched.alpha_bar[t]
        x0 = ((x - torch.sqrt(1 - ab) * eps) / torch.sqrt(ab)).clamp(-1, 1)
        if i + 1 == len(ts):
            x = x0
        else:
            ab2 = sched.alpha_bar[ts[i + 1]]
            x = torch.sqrt(ab2) * x0 + torch.sqrt(1 - ab2) * eps
    return x.clamp(-1, 1)


def noise_for(case, seed, n):
    """Noise that depends only on (case, seed), so results do not change with batch size or GPU."""
    g = torch.Generator().manual_seed(zlib.crc32(f"{case}|{seed}".encode()))
    return torch.randn(n, 1, SIZE, SIZE, generator=g)


@torch.no_grad()
def predict(model, net, slices, case="", steps=None, seed=0, amp=None, batch=None):
    """(N,256,256) MRI in [-1,1] -> (N,256,256) CT in [-1,1]"""
    amp = C.AMP if amp is None else amp
    batch = batch or C.BATCH
    steps = steps or C.DDIM_STEPS
    x = torch.from_numpy(slices)[:, None]
    noise = noise_for(case, seed, len(x)) if model == "diffusion" else None
    sched = Schedule() if model == "diffusion" else None
    out = []
    for i in range(0, len(x), batch):
        xb = x[i:i + batch].to(DEVICE)
        if model == "diffusion":
            y = ddim(net, xb, noise[i:i + batch].to(DEVICE), steps, sched, amp)
        else:
            with torch.autocast(DEVICE, enabled=amp and DEVICE == "cuda"):
                y = net(xb)
        out.append(y.float().clamp(-1, 1).cpu())
    return torch.cat(out)[:, 0].numpy()


def synthesize(model, net, data, case, steps=None, seed=0, amp=None):
    """Full synthetic CT in HU, RAS orientation."""
    zs = np.nonzero(data["mask"].any(axis=(0, 1)))[0]
    pred = predict(model, net, down(data["mri"], zs), case, steps, seed, amp)
    return rebuild(pred, zs, data["mask"])


def load_native(path):
    return nib.load(path).get_fdata(dtype=np.float32)


def gpu_name():
    return torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU"
