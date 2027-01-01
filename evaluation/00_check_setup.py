"""
00_check_setup.py - run this first. Checks paths, packages, GPU, checkpoints and geometry.

  python 00_check_setup.py
  python 00_check_setup.py --submitted cyclegan=/path/cyclegan_val_submission_sct.zip

--submitted regenerates 3 validation cases and compares them with a zip that was already
uploaded to SynthRAD. This proves the new volumes match the ones behind the leaderboard scores.
"""
import argparse
import importlib
import os
import shutil
import tempfile
import zipfile

import numpy as np

import config as C
from svara import core, metrics

ok = True


def report(good, text, warn=False):
    global ok
    print(f"  [{'OK  ' if good else 'WARN' if warn else 'FAIL'}] {text}")
    if not good and not warn:
        ok = False


ap = argparse.ArgumentParser()
ap.add_argument("--submitted", nargs="*", default=[], metavar="MODEL=ZIP")
args = ap.parse_args()

print("\n1. Packages and GPU")
for m in ["cv2", "nibabel", "scipy", "skimage", "pandas", "matplotlib"]:
    try:
        importlib.import_module(m)
        report(True, m)
    except ImportError:
        report(False, f"{m} missing -> pip install -r requirements.txt")
try:
    importlib.import_module("pytorch_msssim")
    report(True, "pytorch_msssim")
except ImportError:
    report(False, "pytorch_msssim missing (needed only for training)", warn=True)
report(shutil.which("TotalSegmentator") is not None, "TotalSegmentator command (needed for 05)", warn=True)
report(core.DEVICE == "cuda", f"GPU: {core.gpu_name()}")

print("\n2. Data")
tr, va, sp = core.train_cases(), core.val_cases(), core.split()
report(len(tr) == 180, f"{len(tr)} training cases in {C.TASK1} (expected 180)")
report(len(va) == 30, f"{len(va)} validation cases in {C.TASK1_VAL} (expected 30)")
print(f"         split by patient: train {len(sp['train'])}, monitor {len(sp['monitor'])}, "
      f"test {len(sp['test36'])}")
npy = f"{C.PROCESSED}/ct"
n = len([f for f in os.listdir(npy) if f.endswith(".npy")]) if os.path.isdir(npy) else 0
report(n > 0, f"{n:,} training slices in {C.PROCESSED} (expected 27,883; needed only for training)", warn=True)
os.makedirs(C.OUT, exist_ok=True)
free = shutil.disk_usage(C.OUT).free / 1e9
report(free > 30, f"{free:.0f} GB free at {C.OUT}", warn=True)

print("\n3. Checkpoints")
nets = {}
for m in C.MODELS:
    try:
        nets[m], ep = core.load_net(m, C.checkpoint("original", m))
        report(True, f"{m}: epoch {ep}  {C.checkpoint('original', m)}")
    except (SystemExit, RuntimeError) as e:
        report(False, str(e)[:300])
print("         expected epochs: pix2pix 50, cyclegan 160, diffusion 150")

print("\n4. Geometry: real CT -> 256x256 slices -> back to the scan. Must land where it started")
trio = core.per_centre(sp["test36"], 1)
for case in trio:
    d = core.load_case(core.case_dir(case, "test36"), with_ct=True)
    zs = np.nonzero(d["mask"].any(axis=(0, 1)))[0]
    back = core.rebuild(core.from_hu(core.down(d["ct"], zs)), zs, d["mask"])
    with tempfile.TemporaryDirectory() as t:
        p = f"{t}/x.nii.gz"
        core.save_like(back, d["ref"], p)
        saved = core.load_native(p)
    gt = core.load_native(f"{core.case_dir(case, 'test36')}/ct.nii.gz")
    mask = core.load_native(f"{core.case_dir(case, 'test36')}/mask.nii.gz") > 0.5
    e = metrics.mae(np.clip(gt, core.HU_MIN, core.HU_MAX), saved, mask)
    report(e < 40, f"{case}: round-trip MAE {e:.1f} HU (this is the error floor of the 256x256 pipeline)")

print("\n5. CycleGAN on the same 3 patients against their real CT")
if "cyclegan" in nets:
    for case in trio:
        d = core.load_case(core.case_dir(case, "test36"), with_ct=True)
        e = metrics.mae(d["ct"], core.synthesize("cyclegan", nets["cyclegan"], d, case), d["mask"])
        report(e < 160, f"{case}: MAE {e:.1f} HU (normal: below about 110; above 160 means misalignment)")

if args.submitted:
    print("\n6. Comparison with the volumes already uploaded")
for item in args.submitted:
    model, zpath = item.split("=", 1)
    limit = 15 if model != "diffusion" else 60      # diffusion starts from different random noise
    with zipfile.ZipFile(zpath) as z, tempfile.TemporaryDirectory() as t:
        names = {os.path.basename(n).replace("sct_", "")[:6]: n for n in z.namelist() if n.endswith(".nii.gz")}
        for case in core.per_centre(sorted(set(names) & set(va)), 1):
            z.extract(names[case], t)
            old = core.load_native(f"{t}/{names[case]}")
            d = core.load_case(core.case_dir(case, "val"))
            new = core.ras_to_native(core.synthesize(model, nets[model], d, case), d["ref"])
            mask = core.ras_to_native(d["mask"], d["ref"])
            same = old.shape == new.shape
            e = metrics.mae(old, new, mask) if same else float("nan")
            report(same and e < limit, f"{model} {case}: mean difference {e:.1f} HU (limit {limit})", warn=True)

print("\n" + ("ALL REQUIRED CHECKS PASSED" if ok else "SOMETHING FAILED - fix the [FAIL] lines before going on") + "\n")
raise SystemExit(0 if ok else 1)
