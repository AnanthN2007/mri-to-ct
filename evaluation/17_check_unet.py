"""
17_check_unet.py - is the existing U-Net fit to join the comparison? No training. About 5-10 min on an A100.
Runs only on SynthRAD patients that every model was trained on. It never opens the external patients, so the
choice of checkpoint cannot be influenced by them.

RULE, FIXED BEFORE RUNNING
  Use unet/checkpoints/epoch_50.pth (end of the finished 50-epoch run) if it passes all of these:
    1. weights load completely, and the file says epoch 50
    2. no NaN, and every synthetic CT contains bone (brightest voxel above 800 HU)
    3. no slice is flipped or shifted (bone overlap with the real CT above 0.5 in every patient)
    4. error had levelled off: epoch 50 within 5 % of epoch 40
  A high error alone is NOT a reason to reject it, and a low one is not a reason to choose it.
  The v3 files are only described, to learn what they contain.

  python 17_check_unet.py
Output: ~/svara_unet_check.zip
"""
import datetime
import glob
import os
import re
import subprocess
import zipfile

try:                                                       # pick the A100 with the most free memory
    q = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.free", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True).stdout.strip().splitlines()
    q = [x.split(", ") for x in q if "A100" in x]
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = max(q, key=lambda x: int(x[2]))[0]
    print("GPU", os.environ["CUDA_VISIBLE_DEVICES"], [f"{x[0]}: {x[2]} MB free" for x in q], flush=True)
except (OSError, ValueError):
    print("no A100 found, using the CPU (slow)", flush=True)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import config as C  # noqa: E402
from svara import core, metrics  # noqa: E402


def conv(a, b):
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True),
                         nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True))


def up(a, b):
    return nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True),
                         nn.Conv2d(a, b, 3, padding=1, bias=False), nn.ReLU(inplace=True))


class UNet(nn.Module):
    """Same network as unet/train_unet.py."""
    def __init__(self):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.enc1, self.enc2, self.enc3, self.enc4, self.bot = conv(1, 64), conv(64, 128), conv(128, 256), conv(256, 512), conv(512, 1024)
        self.up4, self.dec4 = up(1024, 512), nn.Sequential(conv(1024, 512), nn.Dropout2d(0.3))
        self.up3, self.dec3 = up(512, 256), nn.Sequential(conv(512, 256), nn.Dropout2d(0.3))
        self.up2, self.dec2 = up(256, 128), conv(256, 128)
        self.up1, self.dec1 = up(128, 64), conv(128, 64)
        self.out = nn.Sequential(nn.Conv2d(64, 1, 1), nn.Tanh())

    def forward(self, x):
        cat = lambda a, b: torch.cat([F.interpolate(a, size=b.shape[2:], mode="bilinear", align_corners=True) if a.shape[2:] != b.shape[2:] else a, b], 1)
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        d = self.dec4(cat(self.up4(self.bot(self.pool(e4))), e4))
        d = self.dec3(cat(self.up3(d), e3))
        d = self.dec2(cat(self.up2(d), e2))
        return self.out(self.dec1(cat(self.up1(d), e1)))


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = UNet()
    net.load_state_dict(ck["model"], strict=True)
    lr = ck["optimizer"]["param_groups"][0].get("lr") if "optimizer" in ck else None
    return net.to(core.DEVICE).eval(), ck.get("epoch"), lr, {k: v for k, v in ck.get("scheduler", {}).items() if k in ("T_max", "T_0", "last_epoch", "eta_min")}


if __name__ == "__main__":
    out, lines, rows = f"{C.OUT}/unet_check", [], []
    os.makedirs(out, exist_ok=True)

    def say(s):
        lines.append(str(s))
        print(s, flush=True)

    files = {}
    for folder in ("checkpoints", "checkpoints_v3"):
        for p in sorted(glob.glob(f"{C.ROOT}/unet/{folder}/*.pth")):
            files[("v3 " if folder.endswith("v3") else "") + os.path.basename(p)[:-4]] = p
    say(f"files: {list(files)}")
    cases = core.per_centre(core.cases_for("test36"), 4)
    say(f"{len(cases)} SynthRAD training patients: {cases}")
    data = {c: core.load_case(core.case_dir(c, "test36"), with_ct=True) for c in cases}
    keep = {}
    for name, p in sorted(files.items(), key=lambda kv: (kv[0].startswith("v3"), int((re.findall(r"epoch_(\d+)", kv[0]) or [999])[0]))):
        when = datetime.datetime.fromtimestamp(os.path.getmtime(p)).strftime("%d %b %H:%M")
        try:
            net, ep, lr, sch = load(p)
        except Exception as err:
            say(f"{name} ({when}): DOES NOT LOAD: {type(err).__name__}: {str(err)[:200]}")
            continue
        for c, d in data.items():
            v = core.synthesize("unet", net, d, c)
            m, ct = d["mask"], d["ct"]
            r = {"file": name, "stored_epoch": ep, "case": c, "finite": bool(np.isfinite(v).all()), "max_hu": float(v.max()), **metrics.image_metrics(ct, v, m)}
            rows.append(r)
            if name == "epoch_50":
                keep[c] = v
        t = pd.DataFrame(rows).query("file == @name")
        say(f"{name:12s} {when}  stored epoch {ep}  lr {lr}  {sch}  MAE {t.mae_hu.mean():.1f}  PSNR {t.psnr_db.mean():.2f}  SSIM {t.ssim.mean():.3f}  "
            f"bone MAE {t.mae_bone_hu.mean():.0f}  bone Dice {t.bone_dice.mean():.3f}  min bone Dice {t.bone_dice.min():.2f}  finite {t.finite.all()}  lowest max HU {t.max_hu.min():.0f}")
        del net
    d = pd.DataFrame(rows)
    d.to_csv(f"{out}/unet_check.csv", index=False)
    a, b = d[d.file == "epoch_50"], d[d.file == "epoch_40"]
    if len(a):
        test = {"1 loads, epoch 50": bool((a.stored_epoch == 50).all()), "2 finite, bone present": bool(a.finite.all() and (a.max_hu > 800).all()),
                "3 not flipped or shifted": bool((a.bone_dice > 0.5).all()), "4 levelled off": bool(len(b) and abs(a.mae_hu.mean() / b.mae_hu.mean() - 1) < 0.05)}
        for k, v in test.items():
            say(f"  {'PASS' if v else 'FAIL'}  {k}")
        say("RESULT: " + ("epoch_50 passes" if all(test.values()) else "epoch_50 does NOT pass, do not use it yet"))
    p = f"{C.OUT}/original/image_metrics.csv"
    if os.path.exists(p):
        o = pd.read_csv(p)
        say("Other models on the same patients:\n" + o[o.case.isin(cases)].groupby("method")[["mae_hu", "psnr_db", "ssim", "mae_bone_hu", "bone_dice"]].mean().round(3).to_string())
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    show = list(keep)[::4][:3]
    if show:
        fig, ax = plt.subplots(len(show), 4, figsize=(13, 3.4 * len(show)), squeeze=False)
        for r, c in enumerate(show):
            m, ct, v = data[c]["mask"], data[c]["ct"], keep[c]
            z = int(np.nonzero(m.any((0, 1)))[0].max()) - 75
            for a, (g, kw, t) in zip(ax[r], [(data[c]["mri"], dict(cmap="gray"), f"{c} MR"), (np.where(m, ct, -1000), dict(cmap="gray", vmin=-1000, vmax=1500), "real CT"),
                                             (v, dict(cmap="gray", vmin=-1000, vmax=1500), "U-Net"), (np.where(m, v - ct, 0), dict(cmap="RdBu_r", vmin=-600, vmax=600), "U-Net minus real CT")]):
                a.imshow(g[:, :, z].T, origin="lower", **kw)
                a.set_title(t)
                a.axis("off")
        fig.tight_layout()
        fig.savefig(f"{out}/unet_check.png", dpi=75)
    open(f"{out}/unet_check.txt", "w").write("\n".join(lines))
    z = os.path.expanduser("~/svara_unet_check.zip")
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
        for q in ("unet_check.txt", "unet_check.csv", "unet_check.png"):
            if os.path.exists(f"{out}/{q}"):
                f.write(f"{out}/{q}", q)
    print("READY:", z)
