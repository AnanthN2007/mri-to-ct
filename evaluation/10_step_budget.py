"""
10_step_budget.py - how should a fixed budget of 100 denoising steps per patient be spent?

Runs the existing diffusion checkpoint on the 30 unseen validation patients (no real CT here;
the leaderboard scores the volumes) as:
    4 runs x 25 steps,  10 x 10,  2 x 50,  1 x 100
For each it saves the mean of the runs, the first run alone (seed 0), and the SD between runs.

  python 10_step_budget.py --dry        # no GPU: checks that the cases load, writes nothing
  python 10_step_budget.py --limit 1    # one patient, all four settings (about 16 min)
  python 10_step_budget.py              # everything
Finished patients are skipped, so the command can be repeated.
Output: journal_results/step_budget/<setting>/<case>.nii.gz, sd/<setting>/<case>.nii.gz, runs.csv
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

import config as C
from svara import core

SETTINGS = [(4, 25), (10, 10), (2, 50), (1, 100)]      # (runs, steps); each uses 100 steps

ap = argparse.ArgumentParser()
ap.add_argument("--dry", action="store_true")
ap.add_argument("--limit", type=int, default=None, help="only the first N patients")
args = ap.parse_args()

base = f"{C.OUT}/step_budget"
csv = f"{base}/runs.csv"
cases = list(core.cases_for("val"))
print(f"{len(cases)} validation cases: {cases[0]} ... {cases[-1]}")
if len(cases) != 30:
    raise SystemExit("Expected 30 validation cases, stopping.")

if args.dry:
    d = core.load_case(core.case_dir(cases[0], "val"), with_ct=False)
    print("mask", d["mask"].shape, d["mask"].dtype, "voxels inside:", int(np.sum(d["mask"] > 0)))
    print("DRY RUN OK")
    raise SystemExit(0)

import torch  # noqa: E402
gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
print("GPU:", gpu)
if "A100" not in gpu:
    raise SystemExit("Not on an A100. Set CUDA_DEVICE_ORDER=PCI_BUS_ID and CUDA_VISIBLE_DEVICES=2.")

os.makedirs(base, exist_ok=True)
rows = pd.read_csv(csv).to_dict("records") if os.path.exists(csv) else []
net, epoch = core.load_net("diffusion", C.checkpoint("original", "diffusion"))
print("diffusion epoch", epoch)


def check(v, case, mask, what):
    """Stop on the NaN / all-zero failure that spoiled the first Pix2Pix volumes."""
    if not np.isfinite(v).all():
        raise SystemExit(f"{case} {what}: NaN or inf in the output, stopping.")
    if v.max() < 1000 or np.mean(v[mask] == 0) > 0.05:
        raise SystemExit(f"{case} {what}: output looks broken (max {v.max():.0f} HU), stopping.")


todo = cases[:args.limit] if args.limit else cases
for runs, steps in SETTINGS:
    name = f"{runs}x{steps}"
    for i, case in enumerate(todo, 1):
        if any(r["setting"] == name and r["case"] == case for r in rows):
            continue
        d = core.load_case(core.case_dir(case, "val"), with_ct=False)
        mask = np.asarray(d["mask"]) > 0
        t, mean, m2 = time.time(), 0.0, 0.0
        for seed in range(runs):
            v = core.synthesize("diffusion", net, d, case, steps=steps, seed=seed).astype(np.float64)
            check(v, case, mask, f"{name} seed {seed}")
            if seed == 0:
                first = v.astype(np.float32)
            delta = v - mean
            mean = mean + delta / (seed + 1)
            m2 = m2 + delta * (v - mean)
        seconds = round(time.time() - t, 1)

        os.makedirs(f"{base}/{name}", exist_ok=True)
        core.save_like(mean.astype(np.float32), d["ref"], f"{base}/{name}/{case}.nii.gz")
        sd_mean = float("nan")
        if runs > 1:
            sd = np.sqrt(m2 / (runs - 1)).astype(np.float32)
            sd_mean = float(sd[mask].mean())
            for folder in (f"{base}/1x{steps}", f"{base}/sd/{name}"):
                os.makedirs(folder, exist_ok=True)
            core.save_like(first, d["ref"], f"{base}/1x{steps}/{case}.nii.gz")
            core.save_like(sd, d["ref"], f"{base}/sd/{name}/{case}.nii.gz", np.float32)
        rows.append({"setting": name, "runs": runs, "steps": steps, "case": case,
                     "mean_sd_hu": sd_mean, "seconds": seconds})
        pd.DataFrame(rows).to_csv(csv, index=False)
        print(f"{name:>6} {i:>2}/{len(todo)} {case}: SD {sd_mean:.1f} HU, {seconds} s", flush=True)
print(f"\nSaved in {base}")
