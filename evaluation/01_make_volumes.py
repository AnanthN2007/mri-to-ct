"""
01_make_volumes.py - full synthetic CT volumes in the scan's own geometry.

  python 01_make_volumes.py --split test36                      # the 36 cases with a real CT
  python 01_make_volumes.py --split val --tag holdout --zip     # 30 validation cases + upload zips

Finished files are skipped, so the command can be repeated after an interruption.
"""
import argparse
import os
import time
import zipfile

import config as C
from svara import core

ap = argparse.ArgumentParser()
ap.add_argument("--split", choices=["test36", "val"], required=True)
ap.add_argument("--tag", default="original", help="original = existing checkpoints, or a 09_train.py tag")
ap.add_argument("--models", nargs="+", default=C.MODELS, choices=C.MODELS)
ap.add_argument("--zip", action="store_true", help="also write one upload zip per model")
args = ap.parse_args()

cases = core.cases_for(args.split)
print(f"{len(cases)} cases, tag '{args.tag}', on {core.gpu_name()}")
for model in args.models:
    todo = [c for c in cases if not os.path.exists(core.sct_path(args.tag, args.split, model, c))]
    if todo:
        net, epoch = core.load_net(model, C.checkpoint(args.tag, model))
        extra = f", {C.DDIM_STEPS} DDIM steps, seed 0" if model == "diffusion" else ""
        print(f"\n{model} (epoch {epoch}{extra}): {len(todo)} to do")
        t0 = time.time()
        for i, case in enumerate(todo, 1):
            d = core.load_case(core.case_dir(case, args.split))
            core.save_like(core.synthesize(model, net, d, case), d["ref"],
                           core.sct_path(args.tag, args.split, model, case))
            per = (time.time() - t0) / i
            print(f"  {i:>3}/{len(todo)} {case}  {per:5.1f} s/case, {per * (len(todo) - i) / 60:5.1f} min left", flush=True)
        del net
    else:
        print(f"\n{model}: all {len(cases)} already done")
    if args.zip:
        out = f"{C.OUT}/{args.tag}/upload/{model}_{args.tag}_{args.split}_sct.zip"
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:
            for c in cases:
                z.write(core.sct_path(args.tag, args.split, model, c), f"sct_{c}.nii.gz")
        print(f"  upload file: {out}")
