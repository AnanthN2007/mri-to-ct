"""
08_figures.py - paper figures, PNG (300 dpi) and PDF. CPU only.

  python 08_figures.py                       # figures from the existing CSVs and volumes
  python 08_figures.py --tag holdout         # same, for the held-out models
Figures whose inputs do not exist yet are skipped with a message.
Output: journal_results/figures/
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd

import config as C
from svara import core

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="original")
args = ap.parse_args()

OUT = f"{C.OUT}/figures"
os.makedirs(OUT, exist_ok=True)
NAME = {"pix2pix": "Pix2Pix", "cyclegan": "CycleGAN", "diffusion": "Diffusion", "ensemble": "Ensemble"}
COLOR = {"pix2pix": "#00b894", "cyclegan": "#257de0", "diffusion": "#f47230", "ensemble": "#6a4ce2"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#b5b5b5", "axes.linewidth": 0.8, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 9.5,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
                     "grid.color": GRID, "grid.linewidth": 0.7, "legend.frameon": False, "pdf.fonttype": 42})
seen = "36 held-out patients" if args.tag == "holdout" else "36 training patients"


def save(fig, name):
    for e in ("png", "pdf"):
        fig.savefig(f"{OUT}/{name}.{e}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  {name}")


def need(*paths):
    miss = [p for p in paths if not os.path.exists(p)]
    for p in miss:
        print(f"  skipped, not there yet: {p}")
    return not miss


def ms(x):
    return [m for m in NAME if m in set(x)]


def axial(path, z):
    """One axial slice, radiological view: face up, the patient's right on the left of the image."""
    v = nib.as_closest_canonical(nib.load(path))
    return np.rot90(np.asarray(v.dataobj[:, :, z], dtype=np.float32))[:, ::-1]


# ── F1 leaderboard, per patient ──────────────────────────────────────────────
p = f"{C.OUT}/tables/leaderboard_long.csv"
if need(p):
    d = pd.read_csv(p)
    which = args.tag if (d.models == args.tag).any() else "original"
    d = d[d.models == which]
    m = ms(d.method)
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.8), layout="constrained")
    for a, (k, t) in zip(ax, [("mae_hu", "MAE (HU), lower is better"), ("psnr_db", "PSNR (dB), higher is better"),
                              ("ssim", "SSIM, higher is better")]):
        w = d.pivot(index="case", columns="method", values=k)[m]
        a.plot(range(len(m)), w.T.values, color="#c9c9c9", lw=0.5, zorder=1)
        for i, x in enumerate(m):
            b = a.boxplot(w[x], positions=[i], widths=0.42, showfliers=False, patch_artist=True, zorder=3)
            b["boxes"][0].set(facecolor=COLOR[x], alpha=0.85, edgecolor=INK, lw=0.7)
            b["medians"][0].set(color="white", lw=1.6)
            for q in b["whiskers"] + b["caps"]:
                q.set(color=INK, lw=0.7)
        a.set_xticks(range(len(m)), [NAME[x] for x in m], color=INK, fontsize=8 if len(m) < 4 else 7)
        a.set_title(t, loc="left")
        a.grid(axis="x", visible=False)
    save(fig, f"F1_leaderboard_{which}")

# ── F2 qualitative grid: one patient per centre ──────────────────────────────
base = f"{C.OUT}/{args.tag}"
m = [x for x in NAME if glob.glob(f"{C.volume_dir(args.tag, 'test36', x)}/sct_*.nii.gz")]
if m:
    cases = [c for c in core.per_centre(core.cases_for("test36"), 2)
             if all(os.path.exists(core.sct_path(args.tag, "test36", x, c)) for x in m)]
    pick = [next((c for c in cases if core.centre(c) == k), None) for k in "ABC"]
    pick = [c for c in pick if c]
    cols = 2 + len(m)
    fig, ax = plt.subplots(2 * len(pick), cols, figsize=(1.55 * cols, 3.5 * len(pick)), squeeze=False,
                           gridspec_kw={"wspace": 0.03, "hspace": 0.03})
    err = None
    for r, c in enumerate(pick):
        d = core.case_dir(c, "test36")
        mask = nib.as_closest_canonical(nib.load(f"{d}/mask.nii.gz"))
        z = np.nonzero(np.asarray(mask.dataobj).any(axis=(0, 1)))[0]
        z = int(z[int(0.45 * (len(z) - 1))])
        body = axial(f"{d}/mask.nii.gz", z) > 0.5
        mr = axial(f"{d}/mr.nii.gz", z)
        ct = np.where(body, axial(f"{d}/ct.nii.gz", z), -1000)
        ax[2 * r][0].imshow(mr, cmap="gray", vmin=0, vmax=np.percentile(mr[body], 99.5))
        ax[2 * r][1].imshow(ct, cmap="gray", vmin=-250, vmax=1250)
        for j, x in enumerate(m, 2):
            s = axial(core.sct_path(args.tag, "test36", x, c), z)
            ax[2 * r][j].imshow(s, cmap="gray", vmin=-250, vmax=1250)
            err = ax[2 * r + 1][j].imshow(np.where(body, s - ct, 0), cmap="RdBu_r", vmin=-500, vmax=500)
        for j in range(2):
            ax[2 * r + 1][j].axis("off")
        ax[2 * r + 1][1].text(0.97, 0.5, "Synthetic − real\n(HU)", transform=ax[2 * r + 1][1].transAxes,
                              ha="right", va="center", fontsize=8, color=MUTED)
        ax[2 * r][0].set_ylabel(f"Centre {core.centre(c)}\n{c}", fontsize=8)
    for a in ax.flat:
        a.set_xticks([]); a.set_yticks([]); a.grid(False)
        for s in a.spines.values():
            s.set_visible(False)
    for j, t in enumerate(["MRI", "Real CT"] + [NAME[x] for x in m]):
        ax[0][j].set_title(t, fontsize=9)
    cb = fig.colorbar(err, ax=ax, orientation="horizontal", fraction=0.02, pad=0.015, aspect=45)
    cb.set_label("Synthetic − real CT (HU); CT window −250 to 1250 HU", fontsize=8)
    cb.outline.set_visible(False)
    save(fig, f"F2_qualitative_{args.tag}")
else:
    print(f"  skipped F2: no volumes for tag {args.tag}")

# ── F3 Dice per structure ────────────────────────────────────────────────────
p = f"{base}/dice_hd95.csv"
if need(p):
    d = pd.read_csv(p)
    m = ms(d.method)
    g = d.groupby(["structure", "method"]).dice.mean().unstack()[m]
    g = g.loc[g.mean(axis=1).sort_values().index]
    fig, a = plt.subplots(figsize=(6.2, 0.27 * len(g) + 1.0), layout="constrained")
    y = np.arange(len(g))
    a.hlines(y, g.min(axis=1), g.max(axis=1), color="#cfcfcf", lw=1.5, zorder=1)
    for x, mk in zip(m, "osD^"):
        a.scatter(g[x], y, s=36, marker=mk, color=COLOR[x], edgecolor="white", lw=0.8, label=NAME[x], zorder=3)
    a.set_yticks(y, [s.replace("_", " ") for s in g.index], color=INK)
    a.set_xlim(0, 1); a.set_xlabel(f"Mean Dice, {seen}")
    a.grid(axis="y", visible=False)
    a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(m), handletextpad=0.2, columnspacing=1.2)
    save(fig, f"F3_dice_structures_{args.tag}")

# ── F4 diffusion steps ───────────────────────────────────────────────────────
p = f"{base}/diffusion_steps.csv"
if need(p):
    d = pd.read_csv(p)
    g = d.groupby("steps")
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.3), layout="constrained")
    for a, k, t in zip(ax, ["mae_hu", "ssim", "seconds"], ["MAE (HU)", "SSIM", "Seconds per scan"]):
        for _, q in d.groupby("case"):
            q = q.sort_values("steps")
            a.plot(q.steps, q[k], color="#cfcfcf", lw=0.8)
        a.plot(g[k].mean().index, g[k].mean(), color=COLOR["diffusion"], lw=2, marker="o", ms=5, mec="white")
        a.set_xscale("log"); a.set_xticks(sorted(d.steps.unique()), sorted(d.steps.unique())); a.minorticks_off()
        a.set_xlabel("DDIM steps"); a.set_title(t, loc="left")
    save(fig, f"F4_diffusion_steps_{args.tag}")

# ── F5 uncertainty ───────────────────────────────────────────────────────────
p = f"{base}/diffusion_uncertainty.csv"
if need(p):
    u = pd.read_csv(p)
    c = u.case.iloc[0]
    d = core.case_dir(c, "test36")
    z = np.nonzero(np.asarray(nib.as_closest_canonical(nib.load(f"{d}/mask.nii.gz")).dataobj).any(axis=(0, 1)))[0]
    z = int(z[int(0.45 * (len(z) - 1))])
    body = axial(f"{d}/mask.nii.gz", z) > 0.5
    ct = np.where(body, axial(f"{d}/ct.nii.gz", z), -1000)
    mean, sd = axial(f"{base}/uncertainty/mean_{c}.nii.gz", z), axial(f"{base}/uncertainty/sd_{c}.nii.gz", z)
    fig, ax = plt.subplots(1, 4, figsize=(9.2, 2.6), layout="constrained", width_ratios=[1, 1.12, 1.12, 1.25])
    ax[0].imshow(ct, cmap="gray", vmin=-250, vmax=1250); ax[0].set_title(f"Real CT ({c})")
    top = max(float(np.percentile(sd[body], 99)), 1.0)
    for a, img, t, v in [(ax[1], np.abs(np.where(body, mean - ct, 0)), "Absolute error (HU)", 500), (ax[2], sd, "SD between seeds (HU)", top)]:
        h = a.imshow(img, cmap="Blues", vmin=0, vmax=v); a.set_title(t)
        fig.colorbar(h, ax=a, fraction=0.045, pad=0.02).outline.set_visible(False)
    for a in ax[:3]:
        a.set_xticks([]); a.set_yticks([]); a.grid(False)
        for s in a.spines.values():
            s.set_visible(False)
    for _, q in u.groupby("case"):
        ax[3].plot(q.mean_sd_hu, q.mean_abs_error_hu, color="#cfcfcf", lw=0.8)
    g = u.groupby("decile")[["mean_sd_hu", "mean_abs_error_hu"]].mean()
    ax[3].plot(g.mean_sd_hu, g.mean_abs_error_hu, color=COLOR["diffusion"], lw=2, marker="o", ms=5, mec="white")
    ax[3].set_xlabel("SD between seeds (HU), by decile"); ax[3].set_title("Mean absolute error (HU)", loc="left")
    save(fig, f"F5_uncertainty_{args.tag}")

# ── F6 training curves on patients outside the training set ──────────────────
logs = [(x, f"{C.OUT}/training/holdout/{x}/log.csv") for x in C.MODELS]
logs = [(x, p) for x, p in logs if os.path.exists(p)]
if logs:
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6), layout="constrained")
    for x, p in logs:
        d = pd.read_csv(p).dropna(subset=["monitor_mae_hu"])
        for a, k in zip(ax, ["monitor_mae_hu", "monitor_ssim"]):
            a.plot(d.epoch, d[k], color=COLOR[x], lw=2, label=NAME[x])
    for a, t in zip(ax, ["MAE (HU)", "SSIM"]):
        a.set_title(f"{t}, 14 monitoring patients", loc="left"); a.set_xlabel("Epoch")
    ax[0].legend()
    save(fig, "F6_training_curves")
else:
    print("  skipped F6: no held-out training logs yet")
print(f"Saved in {OUT}")
