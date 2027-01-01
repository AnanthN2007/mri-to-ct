"""
18_train_unet.py - trains one plain 2D U-Net from scratch, as a baseline without an adversary or a diffusion process.

FIXED BEFORE TRAINING
  Data       all 180 SynthRAD2023 brain training patients, the same prepared 256 x 256 slices as the other three
             models, no augmentation (none of them used any). The external patients are never read here.
  Network    5-level U-Net, 64 to 1024 channels, batch norm (Miscouridou 2022, arXiv 2206.15441, after Han 2017)
  Loss       L1 (Miscouridou 2022; arXiv 2308.13553; arXiv 2412.06690)
  Optimiser  Adam, learning rate 1e-4, batch 32 (Miscouridou 2022; arXiv 2412.06690)
  Schedule   cosine decay over 100 epochs (arXiv 2308.13553: 100 epochs, cosine, on this same dataset)
  Result     the LAST epoch is used, whatever it scores. No checkpoint is chosen by looking at scores.
  Speed rule if a speed test before epoch 1 predicts more than 10 hours, 50 epochs are used instead of 100. The
             choice depends on speed only and is written to plan.json.

Repeating the command resumes after the last finished epoch.
"""
import argparse
import csv
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F

import config as C
from svara import core
from unet_model import UNet

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=100)
ap.add_argument("--short", type=int, default=50)
ap.add_argument("--max_hours", type=float, default=10)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--keep_every", type=int, default=10)
ap.add_argument("--limit", type=int, default=0, help="use only this many slices (trial)")
ap.add_argument("--run", default=f"{C.OUT}/training/unet_clean/unet")
args = ap.parse_args()

dev, cuda = core.DEVICE, core.DEVICE == "cuda"
if cuda and "A100" not in core.gpu_name():
    raise SystemExit(f"Not on an A100 (found {core.gpu_name()})")
os.makedirs(args.run, exist_ok=True)
latest, plan_path, log_path = f"{args.run}/latest.pth", f"{args.run}/plan.json", f"{args.run}/log.csv"
torch.backends.cudnn.benchmark = True
torch.manual_seed(0)

# ── all slices in memory, as 16-bit integers (step 0.05 HU) ──────────────────
files = sorted(f for f in os.listdir(f"{C.PROCESSED}/ct") if f.endswith(".npy"))
if args.limit:
    files = [files[i] for i in np.linspace(0, len(files) - 1, args.limit).astype(int)]
patients = {f.split("_")[0] for f in files}
if not args.limit and len(patients) != 180:
    raise SystemExit(f"Expected 180 patients in {C.PROCESSED}, found {len(patients)}")
x = np.empty((2, len(files), core.SIZE, core.SIZE), np.int16)


def read(i):
    for k, name in enumerate(("mri", "ct")):
        a = np.load(f"{C.PROCESSED}/{name}/{files[i]}").astype(np.float32)
        if not np.isfinite(a).all():
            raise ValueError(f"bad values in {name}/{files[i]}")
        x[k, i] = np.rint(np.clip(a, -1, 1) * 32767)


t = time.time()
with ThreadPoolExecutor(12) as ex:
    for i, _ in enumerate(ex.map(read, range(len(files)))):
        if i % 5000 == 0:
            print(f"  read {i:,} of {len(files):,} slices", flush=True)
data = torch.from_numpy(x)
free = torch.cuda.mem_get_info()[0] / 1e9 if cuda else 0
if free > 24:
    data = data.to(dev)
print(f"{len(files):,} slices of {len(patients)} patients in {time.time() - t:.0f} s, kept on {data.device}, GPU free {free:.0f} GB", flush=True)

net = UNet().to(dev, memory_format=torch.channels_last)
opt = torch.optim.Adam(net.parameters(), 1e-4)
scaler = torch.amp.GradScaler(dev, enabled=cuda)
steps = len(files) // args.batch


def batch(idx):
    b = data[:, idx.to(data.device)].to(dev, non_blocking=True).float() / 32767
    return b[0][:, None].contiguous(memory_format=torch.channels_last), b[1][:, None].contiguous(memory_format=torch.channels_last)


def step(idx, amp):
    mri, ct = batch(idx)
    with torch.autocast(dev, enabled=amp and cuda):
        y = net(mri)
    loss = F.l1_loss(y.float(), ct)
    opt.zero_grad(set_to_none=True)
    if not torch.isfinite(loss):
        return None
    scaler.scale(loss).backward()
    scaler.step(opt)
    scaler.update()
    return loss.detach()


def save(obj, path):
    torch.save(obj, path + ".part")
    os.replace(path + ".part", path)


start, amp = 0, True
if os.path.exists(latest):
    ck = torch.load(latest, map_location=dev, weights_only=False)
    net.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
    start, amp = ck["epoch"], ck["amp"]
    print(f"Continuing after epoch {start}", flush=True)
if os.path.exists(plan_path):
    plan = json.load(open(plan_path))
else:
    keep = {k: v.clone() for k, v in net.state_dict().items()}
    n = min(150, steps)
    for i in range(n + 10):
        if i == 10:
            torch.cuda.synchronize() if cuda else None
            t = time.time()
        step(torch.randint(0, len(files), (args.batch,)), True)
    torch.cuda.synchronize() if cuda else None
    hours = (time.time() - t) / n * steps * args.epochs / 3600
    net.load_state_dict(keep)                       # the speed test leaves no trace in the model
    opt = torch.optim.Adam(net.parameters(), 1e-4)
    scaler = torch.amp.GradScaler(dev, enabled=cuda)
    plan = {"epochs": args.epochs if hours <= args.max_hours else args.short, "predicted_hours_for_full": round(hours, 2),
            "slices": len(files), "patients": len(patients), "batch": args.batch, "gpu": core.gpu_name()}
    json.dump(plan, open(plan_path, "w"), indent=1)
E = plan["epochs"]
print(f"PLAN {plan}", flush=True)

for epoch in range(start, E):
    lr = 1e-6 + (1e-4 - 1e-6) * (1 + math.cos(math.pi * epoch / E)) / 2
    for g in opt.param_groups:
        g["lr"] = lr
    order = torch.randperm(len(files), generator=torch.Generator().manual_seed(1000 + epoch))
    net.train()
    t, total, bad = time.time(), torch.zeros((), device=dev), 0
    for i in range(steps):
        loss = step(order[i * args.batch:(i + 1) * args.batch], amp)
        if loss is None:
            bad += 1
        else:
            total += loss
    weights_ok = all(torch.isfinite(v).all() for v in net.state_dict().values() if v.is_floating_point())
    if bad > 0.01 * steps or not weights_ok:
        if not amp:
            raise SystemExit("Training is unstable even in full precision, stopping")
        print(f"epoch {epoch + 1}: {bad} bad batches, repeating from the last good epoch in full precision", flush=True)
        if os.path.exists(latest):
            ck = torch.load(latest, map_location="cpu", weights_only=False)
            save({**ck, "amp": False}, latest)
        else:
            save({"model": UNet().state_dict(), "opt": torch.optim.Adam(UNet().parameters(), 1e-4).state_dict(),
                  "scaler": scaler.state_dict(), "epoch": 0, "amp": False}, latest)
        sys.exit(3)
    l1 = float(total) / max(steps - bad, 1)
    row = {"epoch": epoch + 1, "L1": round(l1, 5), "L1_hu": round(l1 * 1500, 1), "lr": f"{lr:.2e}", "seconds": round(time.time() - t, 1), "bad_batches": bad}
    new = not os.path.exists(log_path)
    with open(log_path, "a", newline="") as f:
        w = csv.DictWriter(f, row)
        if new:
            w.writeheader()
        w.writerow(row)
    if (epoch + 1) % args.keep_every == 0 or epoch + 1 == E:
        save({"model": net.state_dict(), "epoch": epoch + 1}, f"{args.run}/epoch_{epoch + 1}.pth")
    save({"model": net.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch + 1, "amp": amp}, latest)
    print(f"epoch {epoch + 1}/{E}  L1 {row['L1_hu']} HU  {row['seconds']} s  about {(E - epoch - 1) * row['seconds'] / 3600:.1f} h left", flush=True)
json.dump({**plan, "finished": time.strftime("%d %b %H:%M")}, open(f"{args.run}/finished.json", "w"))
print("TRAINING FINISHED", flush=True)
