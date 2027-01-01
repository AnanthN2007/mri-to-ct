"""
02_make_ensemble.py - voxel-wise mean of CycleGAN and Diffusion, equal weights.

The weights are fixed at 0.5/0.5 in advance. Do not tune them on the leaderboard or on
the 36 test cases: that would turn the test data into training data.

  python 02_make_ensemble.py --split test36
  python 02_make_ensemble.py --split val --tag holdout --zip
"""
import argparse
import os
import zipfile

import nibabel as nib
import numpy as np

import config as C
from svara import core

ap = argparse.ArgumentParser()
ap.add_argument("--split", choices=["test36", "val"], required=True)
ap.add_argument("--tag", default="original")
ap.add_argument("--members", nargs="+", default=["cyclegan", "diffusion"])
ap.add_argument("--name", default="ensemble")
ap.add_argument("--zip", action="store_true")
args = ap.parse_args()

cases = core.cases_for(args.split)
for case in cases:
    out = core.sct_path(args.tag, args.split, args.name, case)
    if os.path.exists(out):
        continue
    imgs = [nib.load(core.sct_path(args.tag, args.split, m, case)) for m in args.members]
    if any(i.shape != imgs[0].shape or not np.allclose(i.affine, imgs[0].affine, atol=1e-3) for i in imgs):
        raise SystemExit(f"{case}: the volumes do not share one geometry")
    mean = np.mean([i.get_fdata(dtype=np.float32) for i in imgs], axis=0)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    nib.save(nib.Nifti1Image(np.rint(mean).astype(np.int16), imgs[0].affine), out)
print(f"{args.name}: {len(cases)} volumes in {C.volume_dir(args.tag, args.split, args.name)}")
if args.zip:
    z_out = f"{C.OUT}/{args.tag}/upload/{args.name}_{args.tag}_{args.split}_sct.zip"
    os.makedirs(os.path.dirname(z_out), exist_ok=True)
    with zipfile.ZipFile(z_out, "w", zipfile.ZIP_STORED) as z:
        for c in cases:
            z.write(core.sct_path(args.tag, args.split, args.name, c), f"sct_{c}.nii.gz")
    print(f"upload file: {z_out}")
