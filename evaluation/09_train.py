"""
09_train.py - trains any of the three models with the project's original losses and settings.

Held-out runs (Stage 2), one model per GPU:
  CUDA_VISIBLE_DEVICES=0 python 09_train.py --model pix2pix   --tag holdout
  CUDA_VISIBLE_DEVICES=1 python 09_train.py --model cyclegan  --tag holdout
  CUDA_VISIBLE_DEVICES=2 python 09_train.py --model diffusion --tag holdout
Only if Stage 2 is not possible: continue Pix2Pix on all 180 patients from epoch 50 to 150
  python 09_train.py --model pix2pix --tag p2p150 --data all --init

Add --time_only to measure the speed and print the expected total time, then stop.
Repeating the same command resumes from the last finished epoch.

--data split  trains on 130 patients, watches 14 others, never touches the 36 test patients.
--data all    trains on all 180, as before.
The last epoch is used for all results; no checkpoint is chosen by looking at test scores.
"""
import argparse
import csv
import itertools
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

import config as C
from svara import core, nets

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, choices=C.MODELS)
ap.add_argument("--tag", required=True)
ap.add_argument("--data", choices=["split", "all"], default="split")
ap.add_argument("--epochs", type=int, default=150)
ap.add_argument("--init", action="store_true", help="start from the original checkpoint, optimizer included")
ap.add_argument("--monitor_every", type=int, default=5)
ap.add_argument("--keep_every", type=int, default=25)
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--time_only", action="store_true")
args = ap.parse_args()
if args.tag == "original":
    raise SystemExit("The tag 'original' is reserved for the existing checkpoints")

dev, cuda = core.DEVICE, core.DEVICE == "cuda"
run = os.path.dirname(C.checkpoint(args.tag, args.model))
os.makedirs(run, exist_ok=True)
random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
torch.backends.cudnn.benchmark = True


class Slices(Dataset):
    def __init__(self, cases=None, limit=None):
        fs = sorted(f for f in os.listdir(f"{C.PROCESSED}/ct") if f.endswith(".npy"))
        if cases is not None:
            keep = set(cases)
            fs = [f for f in fs if f.split("_")[0] in keep]
        if limit and len(fs) > limit:
            fs = [fs[i] for i in np.linspace(0, len(fs) - 1, limit).astype(int)]
        if not fs:
            raise SystemExit(f"No slices found in {C.PROCESSED}")
        self.files = fs

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        g = lambda k: torch.from_numpy(np.clip(np.load(f"{C.PROCESSED}/{k}/{self.files[i]}").astype(np.float32), -1, 1))[None]
        return g("mri"), g("ct")


sp = core.split()
if args.data == "split":
    assert not set(sp["test36"]) & (set(sp["train"]) | set(sp["monitor"]))
    train, watch, watch_name = Slices(sp["train"]), Slices(sp["monitor"], 100), "14 unseen patients"
else:
    train, watch, watch_name = Slices(), Slices(None, 100), "TRAINING slices"

BATCH = {"pix2pix": 4, "cyclegan": 4, "diffusion": 8}[args.model]
loader = DataLoader(train, BATCH, shuffle=True, num_workers=args.workers, pin_memory=cuda,
                    persistent_workers=args.workers > 0, drop_last=args.model == "diffusion")
watch_loader = DataLoader(watch, 10, num_workers=0)


def cosine(base, epoch, t_max, floor=1e-6):
    """Learning rate for a 0-based epoch, equal to CosineAnnealingLR; exact after a resume too."""
    return floor + (base - floor) * (1 + math.cos(math.pi * epoch / t_max)) / 2


def set_lr(opt, lr):
    for g in opt.param_groups:
        g["lr"] = lr


def ssim_loss(a, b):
    from pytorch_msssim import ssim
    return 1 - ssim((a + 1) / 2, (b + 1) / 2, data_range=1.0, size_average=True)


class Pix2Pix:
    """Conditional GAN + 100 L1 + 10 SSIM; 5 warm-up epochs; two generator updates per batch."""
    def __init__(self):
        self.g, self.d = nets.Pix2PixGenerator().to(dev), nets.Pix2PixDiscriminator().to(dev)
        self.og = torch.optim.Adam(self.g.parameters(), 2e-4, betas=(0.5, 0.999))
        self.od = torch.optim.Adam(self.d.parameters(), 1e-4, betas=(0.5, 0.999))
        self.sc = torch.amp.GradScaler(dev, enabled=cuda)
        self.parts = {"gen": self.g, "disc": self.d, "opt_gen": self.og, "opt_disc": self.od}
        self.gen = self.g

    def begin(self, epoch):
        self.warm = epoch < 5
        set_lr(self.og, cosine(2e-4, epoch, 200)); set_lr(self.od, cosine(1e-4, epoch, 200))
        self.g.train(); self.d.train()

    def step(self, i, mri, ct):
        bce, log = F.binary_cross_entropy_with_logits, {}
        if not self.warm and i % 2 == 0:
            with torch.autocast(dev, enabled=cuda):
                fake = self.g(mri)
                r, f = self.d(torch.cat([mri, ct], 1)), self.d(torch.cat([mri, fake.detach()], 1))
                ld = (bce(r, torch.full_like(r, 0.9)) + bce(f, torch.zeros_like(f))) / 2
            self.od.zero_grad(set_to_none=True)
            self.sc.scale(ld).backward(); self.sc.step(self.od)
            log["D"] = ld.item()
        for _ in range(2):
            with torch.autocast(dev, enabled=cuda):
                fake = self.g(mri)
                adv = torch.zeros((), device=dev)
                if not self.warm:
                    f = self.d(torch.cat([mri, fake], 1))
                    adv = bce(f, torch.ones_like(f))
                l1, ls = F.l1_loss(fake, ct), ssim_loss(fake, ct)
                loss = adv + (50 if self.warm else 100) * l1 + 10 * ls
            self.og.zero_grad(set_to_none=True)
            self.sc.scale(loss).backward(); self.sc.step(self.og); self.sc.update()
        return {**log, "G_adv": adv.item(), "L1": l1.item(), "SSIM_loss": ls.item()}


class CycleGAN:
    """LSGAN + 10 cycle + 5 identity + 5 SSIM against the paired CT; 5 warm-up epochs."""
    def __init__(self):
        self.a, self.b = nets.ResNetGenerator().to(dev), nets.ResNetGenerator().to(dev)     # MRI->CT, CT->MRI
        self.dc, self.dm = nets.PatchDiscriminator().to(dev), nets.PatchDiscriminator().to(dev)
        self.og = torch.optim.Adam(itertools.chain(self.a.parameters(), self.b.parameters()), 2e-4, betas=(0.5, 0.999))
        self.od = torch.optim.Adam(itertools.chain(self.dc.parameters(), self.dm.parameters()), 1e-4, betas=(0.5, 0.999))
        self.parts = {"G_MRI2CT": self.a, "G_CT2MRI": self.b, "D_CT": self.dc, "D_MRI": self.dm,
                      "opt_gen": self.og, "opt_disc": self.od}
        self.gen = self.a

    def begin(self, epoch):
        self.warm = epoch < 5
        set_lr(self.og, cosine(2e-4, epoch, 200)); set_lr(self.od, cosine(1e-4, epoch, 200))
        for m in (self.a, self.b, self.dc, self.dm):
            m.train()

    def step(self, i, mri, ct):
        one = lambda p: F.mse_loss(p, torch.ones_like(p))
        zero = lambda p: F.mse_loss(p, torch.zeros_like(p))
        log = {}
        fct, fmr = self.a(mri), self.b(ct)
        rmr, rct = self.b(fct), self.a(fmr)
        ict, imr = self.a(ct), self.b(mri)
        if not self.warm and i % 2 == 0:
            ld = (one(self.dc(ct)) + zero(self.dc(fct.detach()))) / 2 + (one(self.dm(mri)) + zero(self.dm(fmr.detach()))) / 2
            self.od.zero_grad(set_to_none=True); ld.backward(); self.od.step()
            log["D"] = ld.item()
        adv = torch.zeros((), device=dev) if self.warm else one(self.dc(fct)) + one(self.dm(fmr))
        cyc = 10 * (F.l1_loss(rmr, mri) + F.l1_loss(rct, ct))
        idt = 5 * (F.l1_loss(ict, ct) + F.l1_loss(imr, mri))
        ls = 5 * ssim_loss(fct, ct)
        self.og.zero_grad(set_to_none=True); (adv + cyc + idt + ls).backward(); self.og.step()
        return {**log, "G_adv": adv.item(), "cycle": cyc.item(), "identity": idt.item(), "SSIM_loss": ls.item()}


class Diffusion:
    """Noise MSE + 0.3 L1 on the predicted clean image; AdamW 2e-5; weight average 0.9999."""
    def __init__(self):
        self.net, self.ema = nets.ConditionalUNet().to(dev), nets.ConditionalUNet().to(dev)
        self.ema.load_state_dict(self.net.state_dict())
        self.ema.requires_grad_(False)
        self.opt = torch.optim.AdamW(self.net.parameters(), 2e-5, weight_decay=1e-4)
        self.sc = torch.amp.GradScaler(dev, enabled=cuda, init_scale=512)
        self.sch = core.Schedule()
        self.parts = {"model": self.net, "ema": self.ema, "opt": self.opt}
        self.gen = self.ema

    def begin(self, epoch):
        set_lr(self.opt, cosine(2e-5, epoch, args.epochs))
        self.net.train()

    def step(self, i, mri, ct):
        t = torch.randint(0, self.sch.T, (len(mri),), device=dev)
        ab = self.sch.alpha_bar[t][:, None, None, None]
        with torch.autocast(dev, enabled=cuda):
            noise = torch.randn_like(ct)
            xt = ab.sqrt() * ct + (1 - ab).sqrt() * noise
            eps = self.net(xt, t, mri)
            mse = F.mse_loss(eps, noise)
            x0 = ((xt - (1 - ab).sqrt() * eps) / ab.sqrt().clamp(min=1e-5)).clamp(-1, 1)
            l1 = F.l1_loss(x0, ct)
            loss = mse + 0.3 * l1
        self.opt.zero_grad(set_to_none=True)
        if not torch.isfinite(loss):
            return {}
        self.sc.scale(loss).backward()
        self.sc.unscale_(self.opt)
        norm = nn.utils.clip_grad_norm_(self.net.parameters(), 0.5)
        if torch.isfinite(norm):
            self.sc.step(self.opt)
        self.sc.update()
        if torch.isfinite(norm):
            with torch.no_grad():
                for e, p in zip(self.ema.parameters(), self.net.parameters()):
                    e.mul_(0.9999).add_(p, alpha=1e-4)
        return {"noise_MSE": mse.item(), "x0_L1": l1.item()}


@torch.no_grad()
def monitor(tr):
    """MAE (HU), PSNR and SSIM on 100 fixed slices, inside the body."""
    from skimage.metrics import structural_similarity
    tr.gen.eval()
    m, p, s = [], [], []
    for k, (mri, ct) in enumerate(watch_loader):
        y = core.predict(args.model, tr.gen, mri[:, 0].numpy(), f"monitor{k}", steps=25)
        for a, b, x in zip(y, ct[:, 0].numpy(), mri[:, 0].numpy()):
            body = (x > -0.999) | (b > -0.999)
            a, b = core.to_hu(a), core.to_hu(b)
            m.append(np.abs(a - b)[body].mean())
            p.append(10 * np.log10(4024 ** 2 / np.mean((a - b)[body].astype(np.float64) ** 2)))
            s.append(structural_similarity(b, np.where(body, a, core.HU_MIN), data_range=4024, full=True)[1][body].mean())
    return float(np.mean(m)), float(np.mean(p)), float(np.mean(s))


def pack(tr, epoch):
    # 'epoch' keeps each project's own convention so that the old scripts can read these files
    return {**{k: v.state_dict() for k, v in tr.parts.items()},
            "epoch": epoch - 1 if args.model == "diffusion" else epoch, "epochs_done": epoch, "args": vars(args)}


def save(obj, path):
    torch.save(obj, path + ".part")
    os.replace(path + ".part", path)


tr = {"pix2pix": Pix2Pix, "cyclegan": CycleGAN, "diffusion": Diffusion}[args.model]()
start, latest = 0, f"{run}/latest.pth"
src = latest if os.path.exists(latest) else C.checkpoint("original", args.model) if args.init else None
if src:
    ck = torch.load(src, map_location=dev, weights_only=False)
    for k, v in tr.parts.items():
        v.load_state_dict(ck[k])
    if hasattr(tr, "sc") and "scaler" in ck:
        tr.sc.load_state_dict(ck["scaler"])
    start = ck.get("epochs_done", ck["epoch"] + (args.model == "diffusion"))
    print(f"Continuing from {src} (epoch {start})")
    del ck
    torch.manual_seed(args.seed + start)

print(f"{args.model} / {args.tag}: {len(train):,} slices, epochs {start + 1}-{args.epochs}, "
      f"batch {BATCH}, monitored on {watch_name}, {core.gpu_name()}\nOutput: {run}", flush=True)
log_path = f"{run}/log.csv"

for epoch in range(start, args.epochs):
    tr.begin(max(epoch, 5) if args.time_only else epoch)     # time the full loss, not the warm-up
    sums, t0, timed = {}, time.time(), None
    for i, (mri, ct) in enumerate(loader):
        out = tr.step(i, mri.to(dev, non_blocking=True), ct.to(dev, non_blocking=True))
        for k, v in out.items():
            a = sums.setdefault(k, [0.0, 0])
            a[0] += v; a[1] += 1
        if i == 50:
            timed = time.time()
        if timed and i == 250 or args.time_only and i + 1 == len(loader):
            sec = (time.time() - timed) / (i - 50) * len(loader) if timed and i > 50 else time.time() - t0
            if epoch == start:
                print(f"  about {sec / 60:.1f} min per epoch -> {sec * (args.epochs - start) / 3600:.0f} h "
                      f"({sec * (args.epochs - start) / 86400:.1f} days) for the remaining epochs"
                      + ("; the first 5 epochs are faster (warm-up)" if tr.__class__ is not Diffusion and start < 5 else ""),
                      flush=True)
            if args.time_only:
                raise SystemExit(0)
    done = epoch + 1
    row = {"epoch": done, "minutes": round((time.time() - t0) / 60, 2),
           **{k: round(a[0] / a[1], 5) for k, a in sums.items()}}
    look = done % args.monitor_every == 0 or done in (1, args.epochs)
    row["monitor_mae_hu"], row["monitor_psnr_db"], row["monitor_ssim"] = \
        [round(v, 4) for v in monitor(tr)] if look else ("", "", "")
    row["monitored_on"] = watch_name
    cols = ["epoch", "minutes", "D", "G_adv", "L1", "cycle", "identity", "SSIM_loss", "noise_MSE", "x0_L1",
            "monitor_mae_hu", "monitor_psnr_db", "monitor_ssim", "monitored_on"]
    new = not os.path.exists(log_path)
    with open(log_path, "a", newline="") as f:
        w = csv.DictWriter(f, cols, restval="")
        if new:
            w.writeheader()
        w.writerow(row)
    obj = pack(tr, done)
    if hasattr(tr, "sc"):
        obj["scaler"] = tr.sc.state_dict()
    save(obj, latest)
    if done % args.keep_every == 0:
        # snapshots hold only the network used for inference, to save disk
        k = core.KEYS[args.model]
        save({k: obj[k], "epoch": obj["epoch"]}, f"{run}/epoch_{done}.pth")
    print("  ".join(f"{k} {v}" for k, v in row.items() if v != "" and k != "monitored_on"), flush=True)
print("Training finished")
