"""
05_dice_hd95.py - anatomy check: TotalSegmentator 'brain_structures' on the real CT and on
every synthetic CT of the same patient, then Dice and HD95 (mm) per structure.

  python 05_dice_hd95.py --tag original
Segmentations are kept and skipped when they exist, so the command can be repeated.
Output: journal_results/<tag>/dice_hd95.csv
"""
import argparse
import glob
import os
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor

import nibabel as nib
import numpy as np
import pandas as pd

import config as C
from svara import core, metrics

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="original")
ap.add_argument("--methods", nargs="+", default=C.MODELS + ["ensemble"])
ap.add_argument("--device", default="gpu")
args = ap.parse_args()
REAL = f"{C.OUT}/real_ct_test36"


def real_ct(case):
    """Real CT treated like the synthetic one: clipped to [-1000, 2000] HU, air outside the mask."""
    out = f"{REAL}/ct_{case}.nii.gz"
    if not os.path.exists(out):
        d = core.case_dir(case, "test36")
        img = nib.load(f"{d}/ct.nii.gz")
        ct = np.clip(img.get_fdata(dtype=np.float32), core.HU_MIN, core.HU_MAX)
        ct[core.load_native(f"{d}/mask.nii.gz") <= 0.5] = core.HU_MIN
        os.makedirs(REAL, exist_ok=True)
        nib.save(nib.Nifti1Image(np.rint(ct).astype(np.int16), img.affine), out)
    return out


def segment(src, dst):
    if os.path.exists(f"{dst}/.done"):
        return
    shutil.rmtree(dst, ignore_errors=True)
    os.makedirs(dst)
    r = subprocess.run(["TotalSegmentator", "-i", src, "-o", dst, "-ta", "brain_structures",
                        "-d", args.device], capture_output=True, text=True)
    if r.returncode or not glob.glob(f"{dst}/*.nii.gz"):
        raise SystemExit(f"TotalSegmentator failed on {src}\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}\n"
                         "If it mentions a license: brain_structures needs the free academic one,\n"
                         "  totalseg_set_license -l <your key>")
    open(f"{dst}/.done", "w").close()


def compare(job):
    method, case, real_dir, fake_dir = job
    rows = []
    for f in sorted(glob.glob(f"{real_dir}/*.nii.gz")):
        name = os.path.basename(f)
        img = nib.load(f)
        a = np.asarray(img.dataobj) > 0
        fp = f"{fake_dir}/{name}"
        b = np.asarray(nib.load(fp).dataobj) > 0 if os.path.exists(fp) else np.zeros_like(a)
        if not a.any():
            continue            # structure not in the field of view of the real scan
        rows.append({"tag": args.tag, "method": method, "case": case, "centre": core.centre(case),
                     "structure": name[:-7], "dice": metrics.dice(a, b),
                     "hd95_mm": metrics.hd95(a, b, img.header.get_zooms()[:3]),
                     "real_voxels": int(a.sum()), "synthetic_voxels": int(b.sum())})
    return rows


if __name__ == "__main__":
    jobs, cases = [], core.cases_for("test36")
    for i, case in enumerate(cases, 1):
        rd = f"{REAL}/seg/{case}"
        segment(real_ct(case), rd)
        for m in args.methods:
            src = core.sct_path(args.tag, "test36", m, case)
            if os.path.exists(src):
                fd = f"{C.OUT}/{args.tag}/seg/{m}/{case}"
                segment(src, fd)
                jobs.append((m, case, rd, fd))
        print(f"  segmented {i}/{len(cases)} {case}", flush=True)
    with ProcessPoolExecutor(C.WORKERS) as ex:
        rows = [r for rs in ex.map(compare, jobs) for r in rs]
    df = pd.DataFrame(rows)
    out = f"{C.OUT}/{args.tag}/dice_hd95.csv"
    df.to_csv(out, index=False)
    print("\nMean Dice / HD95 per method (every structure of every patient):")
    print(df.groupby("method", sort=False)[["dice", "hd95_mm"]].mean().round(3).to_string())
    print(f"\nSaved {out}")
