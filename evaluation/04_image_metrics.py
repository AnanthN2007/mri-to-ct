"""
04_image_metrics.py - official SynthRAD metrics plus bone / soft tissue / air errors,
per patient, on the 36 cases that have a real CT.

  python 04_image_metrics.py --tag original
Output: journal_results/<tag>/image_metrics.csv
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import config as C
from svara import core, metrics

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="original")
ap.add_argument("--methods", nargs="+", default=C.MODELS + ["ensemble"])
args = ap.parse_args()


def one(job):
    method, case = job
    d = core.case_dir(case, "test36")
    gt = core.load_native(f"{d}/ct.nii.gz")
    mask = core.load_native(f"{d}/mask.nii.gz") > 0.5
    pred = core.load_native(core.sct_path(args.tag, "test36", method, case))
    return {"tag": args.tag, "method": method, "case": case, "centre": core.centre(case),
            **metrics.image_metrics(gt, pred, mask)}


if __name__ == "__main__":
    jobs = []
    for m in args.methods:
        have = [c for c in core.cases_for("test36") if os.path.exists(core.sct_path(args.tag, "test36", m, c))]
        print(f"{m}: {len(have)} volumes")
        jobs += [(m, c) for c in have]
    with ProcessPoolExecutor(C.WORKERS) as ex:
        rows = list(ex.map(one, jobs))
    df = pd.DataFrame(rows)
    out = f"{C.OUT}/{args.tag}/image_metrics.csv"
    df.to_csv(out, index=False)
    seen = "TRAINING cases (the models have seen them)" if args.tag == "original" else "held-out cases"
    print(f"\nMean over {df.case.nunique()} {seen}:")
    print(df.groupby("method", sort=False).mean(numeric_only=True).round(3).to_string())
    print(f"\nSaved {out}")
