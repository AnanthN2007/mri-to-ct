"""
06_diffusion_study.py - two questions about the diffusion model:
  a) How do quality and time change with the number of DDIM steps?
  b) Does the spread between random seeds show where the model is wrong, and does
     averaging 5 samples help?

  python 06_diffusion_study.py --tag original          # 2 patients per centre = 6 cases
Rows already in the CSV are skipped, so the command can be repeated.
Output: journal_results/<tag>/diffusion_steps.csv, diffusion_seeds.csv, diffusion_uncertainty.csv
        and mean/SD volumes in journal_results/<tag>/uncertainty/
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import config as C
from svara import core, metrics

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="original")
ap.add_argument("--per_centre", type=int, default=2)
ap.add_argument("--steps", nargs="+", type=int, default=[10, 25, 50, 100])
ap.add_argument("--seeds", type=int, default=5)
args = ap.parse_args()

base = f"{C.OUT}/{args.tag}"
cases = core.per_centre(core.cases_for("test36"), args.per_centre)
net, epoch = core.load_net("diffusion", C.checkpoint(args.tag, "diffusion"))
print(f"diffusion epoch {epoch}, cases {cases}")


def table(name):
    p = f"{base}/{name}.csv"
    return pd.read_csv(p).to_dict("records") if os.path.exists(p) else []


def save(name, rows):
    os.makedirs(base, exist_ok=True)
    pd.DataFrame(rows).to_csv(f"{base}/{name}.csv", index=False)


steps_rows, seed_rows, unc_rows = table("diffusion_steps"), table("diffusion_seeds"), table("diffusion_uncertainty")
for case in cases:
    need_steps = [s for s in args.steps if not any(r["case"] == case and r["steps"] == s for r in steps_rows)]
    need_seeds = not any(r["case"] == case for r in unc_rows)
    if not need_steps and not need_seeds:
        print(f"{case}: done")
        continue
    d = core.load_case(core.case_dir(case, "test36"), with_ct=True)
    gt, mask = d["ct"], d["mask"]

    for s in need_steps:
        t = time.time()
        v = core.synthesize("diffusion", net, d, case, steps=s, seed=0)
        steps_rows.append({"case": case, "centre": core.centre(case), "steps": s, "seconds": round(time.time() - t, 1),
                           **metrics.image_metrics(gt, v, mask)})
        save("diffusion_steps", steps_rows)
        print(f"{case} steps {s:>3}: MAE {steps_rows[-1]['mae_hu']:.1f} HU, {steps_rows[-1]['seconds']} s", flush=True)

    if need_seeds:
        seed_rows = [r for r in seed_rows if r["case"] != case]
        n, mean, m2 = 0, np.zeros(gt.shape, np.float64), np.zeros(gt.shape, np.float64)
        for seed in range(args.seeds):
            v = core.synthesize("diffusion", net, d, case, seed=seed).astype(np.float64)
            seed_rows.append({"case": case, "centre": core.centre(case), "seed": str(seed),
                              **metrics.image_metrics(gt, v.astype(np.float32), mask)})
            n += 1
            delta = v - mean
            mean += delta / n
            m2 += delta * (v - mean)
        sd, mean = np.sqrt(m2 / max(n - 1, 1)).astype(np.float32), mean.astype(np.float32)
        seed_rows.append({"case": case, "centre": core.centre(case), "seed": f"mean_of_{args.seeds}",
                          **metrics.image_metrics(gt, mean, mask)})
        core.save_like(sd, d["ref"], f"{base}/uncertainty/sd_{case}.nii.gz", np.float32)
        core.save_like(mean, d["ref"], f"{base}/uncertainty/mean_{case}.nii.gz")
        u, e = sd[mask], np.abs(mean - gt)[mask]
        pick = np.random.default_rng(0).choice(u.size, min(200_000, u.size), replace=False)
        rho = float(spearmanr(u[pick], e[pick]).statistic)
        edges = np.quantile(u, np.linspace(0, 1, 11))
        b = np.clip(np.searchsorted(edges, u, side="right") - 1, 0, 9)
        for k in range(10):
            if (b == k).any():
                unc_rows.append({"case": case, "centre": core.centre(case), "decile": k + 1,
                                 "mean_sd_hu": float(u[b == k].mean()), "mean_abs_error_hu": float(e[b == k].mean()),
                                 "spearman_case": rho})
        save("diffusion_seeds", seed_rows)
        save("diffusion_uncertainty", unc_rows)
        print(f"{case} seeds: single MAE {np.mean([r['mae_hu'] for r in seed_rows if r['case'] == case][:-1]):.1f}, "
              f"mean of {args.seeds} MAE {seed_rows[-1]['mae_hu']:.1f} HU, SD-error correlation {rho:.2f}", flush=True)
print(f"\nSaved in {base}")
