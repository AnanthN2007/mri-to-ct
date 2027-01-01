"""
13_where_is_the_error.py - CPU only, about 10-20 min. No model is run.
Splits each external error into: inside the head / empty space around the head, and draws example slices.
Also tests a simple clean-up that needs no CT: set everything outside the MR head outline to -1000 HU.
  python 13_where_is_the_error.py
Output: journal_results/external/error_regions.csv and external/examples/*.png, packed in ~/svara_error_check.zip
"""
import importlib, os, sys, zipfile
from concurrent.futures import ProcessPoolExecutor
sys.argv = ["11_external.py", "score"]
X = importlib.import_module("11_external")
import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
import config as C

METHODS = ["pix2pix", "cyclegan", "1x100", "1x50", "1x25", "1x10", "2x50", "4x25", "10x10"]
SHOW = ["VS_sub-13", "MEN_sub-12", "CVD_sub-12", "VS_sub-08"]          # face removed; chosen before looking
ras = lambda p: nib.as_closest_canonical(nib.load(p)).get_fdata(dtype=np.float32)


def load(case):
    d = f"{X.DATA}/{case}"
    ct, mr, mask = ras(f"{d}/ct.nii.gz"), ras(f"{d}/mr.nii.gz"), ras(f"{d}/mask.nii.gz") > 0.5
    b = ndi.binary_opening(ct > -300, iterations=2)
    lab, n = ndi.label(b)
    b = lab == 1 + int(np.argmax(np.bincount(lab.ravel())[1:]))
    b = ndi.binary_fill_holes(ndi.binary_closing(np.pad(b, 6), iterations=4)[6:-6, 6:-6, 6:-6])
    for z in range(b.shape[2]):
        b[:, :, z] = ndi.binary_fill_holes(b[:, :, z])
    head = ndi.binary_dilation(X.outline(mr), iterations=2)
    return ct, mr, mask, b, head


def one(case):
    ct, mr, mask, body, head = load(case)
    inside, outside = mask & body, mask & ~body
    bone, rows = mask & (ct > 250), []
    for m in METHODS:
        v = ras(X.vol(m, case))
        e = np.abs(v - ct)
        clean = np.where(head, v, -1000)
        ec = np.abs(clean - ct)
        f = lambda a, r: float(a[r].mean(dtype=np.float64))
        rows.append({"case": case, "method": m, "mae": f(e, mask), "mae_head": f(e, inside), "mae_around": f(e, outside),
                     "share_around": float(outside.sum() / mask.sum()), "mean_pred_around": f(v, outside), "mean_ct_around": f(ct, outside),
                     "mae_cleaned": f(ec, mask), "mae_head_cleaned": f(ec, inside), "mae_bone": f(e, bone),
                     "inner_air": f(e, inside & (ct < -200)), "ct_bone_median": float(np.median(ct[bone])), "pred_bone_median": float(np.median(v[bone]))})
    return rows


def draw(case, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ct, mr, mask, body, head = load(case)
    ms = ["pix2pix", "cyclegan", "1x100", "1x25", "4x25"]
    top = X.bbox(mask)[1][2]
    for tag, z in (("upper", top - 55), ("base", top - 115)):
        fig, ax = plt.subplots(3, 6, figsize=(17, 9))
        g = ct[:, :, z].T
        ax[0, 0].imshow(mr[:, :, z].T, cmap="gray", origin="lower", vmax=np.percentile(mr[mask], 99)); ax[0, 0].set_title(f"{case} MR")
        ax[1, 0].imshow(g, cmap="gray", origin="lower", vmin=-1000, vmax=1500); ax[1, 0].set_title("real CT")
        ax[2, 0].imshow(g, cmap="gray", origin="lower", vmin=-1000, vmax=-800); ax[2, 0].set_title("real CT, air window")
        for k, m in enumerate(ms, 1):
            v = ras(X.vol(m, case))[:, :, z].T
            ax[0, k].imshow(v, cmap="gray", origin="lower", vmin=-1000, vmax=1500); ax[0, k].set_title(m)
            ax[1, k].imshow(np.where(mask[:, :, z].T, v - g, 0), cmap="RdBu_r", origin="lower", vmin=-600, vmax=600); ax[1, k].set_title(m + " minus real CT")
            ax[2, k].imshow(v, cmap="gray", origin="lower", vmin=-1000, vmax=-800); ax[2, k].set_title(m + ", air window")
        for a in ax.ravel():
            a.axis("off")
        fig.tight_layout()
        fig.savefig(f"{out}/{case}_{tag}.png", dpi=75)
        plt.close(fig)


if __name__ == "__main__":
    ids, rows = X.cases(), []
    out = f"{X.OUT}/examples"
    os.makedirs(out, exist_ok=True)
    for c in [c for c in SHOW if c in ids] or ids[:1]:
        draw(c, out)
        print("drawn", c, flush=True)
    with ProcessPoolExecutor(C.WORKERS) as ex:
        for i, r in enumerate(ex.map(one, ids), 1):
            rows += r
            print(f"  {i}/{len(ids)}", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(f"{X.OUT}/error_regions.csv", index=False)
    z = os.path.expanduser("~/svara_error_check.zip")
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
        f.write(f"{X.OUT}/error_regions.csv", "error_regions.csv")
        for p in sorted(os.listdir(out)):
            f.write(f"{out}/{p}", f"examples/{p}")
    print(d.groupby("method", sort=False).mean(numeric_only=True).round(1).to_string())
    print("READY:", z)
