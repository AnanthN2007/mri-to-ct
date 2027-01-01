"""
15_reviewer_checks.py - CPU only. No model is run. Two checks behind sentences the paper needs.
  A. Headrest: do the real training CTs hold headrests and straps in the air around the head, do the models draw
     them, and are they missing from the external CTs?
  B. Head size: is the MR head outline larger than the CT outline in the external data, and does the synthetic
     skull have the right size?
Same measurements on 36 SynthRAD patients (seen in training) and the 60 external patients.
     (The MR outline method itself reads about 1.5 mm large on a phantom, so skin_minus_ct, where both outlines are
     taken from CT-like images in the same way, is the fair number; MR-CT is only compared between the two datasets.)
  python 15_reviewer_checks.py
Output: journal_results/external/reviewer_checks.csv and three example pictures, packed in ~/svara_reviewer_checks.zip
"""
import glob
import importlib
import os
import zipfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

E = importlib.import_module("13_where_is_the_error")
X, C, ras = E.X, E.C, E.ras
TRAIN = {"pix2pix": "pix2pix", "cyclegan": "cyclegan", "diffusion": "1x100"}
VOLS = f"{C.OUT}/original/volumes_test36"
radius = lambda m: np.sqrt(m.sum((0, 1)) / np.pi)             # radius of a circle with the same area, per slice, mm


def paths(job):
    where, case = job
    if where == "external":
        return f"{X.DATA}/{case}", {m: X.vol(m, case) for m in ("pix2pix", "cyclegan", "1x100", "4x25")}
    return f"{C.TASK1}/{case}", {n: f"{VOLS}/{m}/sct_{case}.nii.gz" for m, n in TRAIN.items()}


def biggest(b):
    lab, n = ndi.label(b)
    return lab == 1 + int(np.argmax(np.bincount(lab.ravel())[1:])) if n else b


def filled(b):
    b = ndi.binary_closing(np.pad(b, 6), iterations=4)[6:-6, 6:-6, 6:-6]
    return np.stack([ndi.binary_fill_holes(b[:, :, z]) for z in range(b.shape[2])], 2)


def one(job):
    folder, vols = paths(job)
    try:
        ct, mr, mask = ras(f"{folder}/ct.nii.gz"), ras(f"{folder}/mr.nii.gz"), ras(f"{folder}/mask.nii.gz") > 0.5
        head = X.outline(mr)
        near = ndi.binary_dilation(head, iterations=8)
        skin = lambda v: filled(biggest(ndi.binary_opening((v > -300) & near, iterations=2)))
        body = skin(ct)
        far, top = mask & ~near & ~body, X.bbox(head)[1][2]
        s = slice(max(top - 80, 0), top - 30)                 # upper head: no face, neck or skull base
        skull = lambda v: radius(filled(biggest((v > 500) & near))[:, :, s])
        r_mr, r_ct, k_ct = radius(head[:, :, s]), radius(body[:, :, s]), skull(ct)
        rows = []
        for m, p in {"real CT": None, **vols}.items():
            v = ct if p is None else ras(p)
            e = np.abs(v - ct)
            f = lambda r: float(e[r].mean(dtype=np.float64))
            rows.append({"data": job[0], "case": job[1], "method": m,
                         "far_mean_hu": float(v[far].mean(dtype=np.float64)), "far_percent_above_-900": 100 * float((v[far] > -900).mean()),
                         "far_percent_above_-500": 100 * float((v[far] > -500).mean()),
                         "mae_head": f(mask & body), "mae_around": f(mask & ~body), "mae": f(mask),
                         "mr_minus_ct_radius_mm": float((r_mr - r_ct).mean()), "skin_minus_ct_radius_mm": float((radius(skin(v)[:, :, s]) - r_ct).mean()),
                         "skull_minus_ct_radius_mm": float((skull(v) - k_ct).mean())})
        return rows
    except Exception as err:
        print(f"  ERROR {job}: {type(err).__name__}: {err}", flush=True)
        return []


def draw(jobs, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for job in jobs:
        folder, vols = paths(job)
        ct, mr, mask = ras(f"{folder}/ct.nii.gz"), ras(f"{folder}/mr.nii.gz"), ras(f"{folder}/mask.nii.gz") > 0.5
        z = X.bbox(mask)[1][2] - 60
        show = {"real CT": ct, **{m: ras(p) for m, p in vols.items()}}
        fig, ax = plt.subplots(2, len(show), figsize=(3 * len(show), 6.4))
        for k, (m, v) in enumerate(show.items()):
            g = np.where(mask[:, :, z], v[:, :, z], -1000).T
            ax[0, k].imshow(g, cmap="gray", origin="lower", vmin=-1000, vmax=1500)
            ax[1, k].imshow(g, cmap="gray", origin="lower", vmin=-1000, vmax=-600)
            ax[0, k].set_title(f"{job[1]} {m}" if k == 0 else m)
        for a in ax.ravel():
            a.axis("off")
        fig.tight_layout()
        fig.savefig(f"{out}/{job[0]}_{job[1]}.png", dpi=75)
        plt.close(fig)


if __name__ == "__main__":
    have = [{os.path.basename(p)[4:-7] for p in glob.glob(f"{VOLS}/{m}/sct_*.nii.gz")} for m in TRAIN]
    train = sorted(set.intersection(*have))
    jobs = [("training", c) for c in train] + [("external", c) for c in X.cases()]
    print(f"{len(train)} SynthRAD patients, {len(jobs) - len(train)} external patients", flush=True)
    out, rows = f"{X.OUT}/headrest", []
    os.makedirs(out, exist_ok=True)
    draw([("training", next(c for c in train if c[2] == k)) for k in sorted({c[2] for c in train})], out)
    with ProcessPoolExecutor(min(C.WORKERS, 6)) as ex:
        for i, r in enumerate(ex.map(one, jobs), 1):
            rows += r
            print(f"  {i}/{len(jobs)}", flush=True)
    d = pd.DataFrame(rows)
    p = f"{X.OUT}/reviewer_checks.csv"
    d.to_csv(p, index=False)
    z = os.path.expanduser("~/svara_reviewer_checks.zip")
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
        f.write(p, "reviewer_checks.csv")
        for q in sorted(os.listdir(out)):
            f.write(f"{out}/{q}", f"pictures/{q}")
    t = d.groupby(["data", "method"], sort=False).mean(numeric_only=True).round(1)
    t.columns = ["farHU", "far>-900%", "far>-500%", "head", "around", "all", "MR-CT", "skin-CT", "skull-CT"]
    print(t.to_string())
    print("READY:", z)
