"""
07_stats_tables.py - every table and significance test for the paper. CPU only, about a minute.

  python 07_stats_tables.py
Uses whatever exists: leaderboard/*.json plus the CSVs made by 03-06.
To add a new SynthRAD result, save its metrics.json as leaderboard/<name>.json
(for example leaderboard/ensemble.json) and run this again. Results of the Stage 2
models must end in _holdout (leaderboard/pix2pix_holdout.json); they get their own table.
Output: journal_results/tables/results.md, plus one .csv and one .tex per main table
"""
import glob
import itertools
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

import config as C

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = f"{C.OUT}/tables"
os.makedirs(OUT, exist_ok=True)
NAME = {"pix2pix": "Pix2Pix", "cyclegan": "CycleGAN", "diffusion": "Diffusion", "ensemble": "Ensemble"}
METRIC = {  # column: (label, decimals, +1 = higher is better)
    "mae_hu": ("MAE (HU)", 1, -1), "psnr_db": ("PSNR (dB)", 2, 1), "ssim": ("SSIM", 3, 1),
    "mae_bone_hu": ("Bone MAE (HU)", 1, -1), "mae_soft_hu": ("Soft-tissue MAE (HU)", 1, -1),
    "mae_air_hu": ("Air MAE (HU)", 1, -1), "me_bone_hu": ("Bone bias (HU)", 1, 0),
    "bone_dice": ("Bone Dice", 3, 1), "dice": ("Dice", 3, 1), "hd95_mm": ("HD95 (mm)", 2, -1)}
md = ["# Results\n", "All values are mean ± SD over patients. Pairwise tests: Wilcoxon signed-rank on the same "
      "patients, Holm-corrected within each metric. CI = 95 % bootstrap interval of the mean difference.\n"]


def order(ms):
    return [m for m in NAME if m in ms] + sorted(m for m in ms if m not in NAME)


def nice(m):
    return NAME.get(m, m)


def md_table(df):
    head = [""] + list(df.columns)
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join([str(i)] + [str(v) for v in r]) + " |" for i, r in zip(df.index, df.values)]
    return "\n".join(lines) + "\n"


def emit(df, name, title, tex=False):
    if not len(df):
        return              # fewer than 6 patients: no test possible
    df.to_csv(f"{OUT}/{name}.csv")
    md.append(f"## {title}\n\n{md_table(df)}")
    if tex:
        cols = " & ".join([""] + [c.replace("%", r"\%") for c in df.columns])
        body = " \\\\\n".join(" & ".join([str(i)] + [str(v).replace("±", r"$\pm$") for v in r])
                              for i, r in zip(df.index, df.values))
        with open(f"{OUT}/{name}.tex", "w") as f:
            f.write("\\begin{tabular}{l" + "c" * len(df.columns) + "}\n\\hline\n" + cols + " \\\\\n\\hline\n"
                    + body + " \\\\\n\\hline\n\\end{tabular}\n")


def summary(long, metrics):
    rows = {}
    for m in order(long.method.unique()):
        d = long[long.method == m]
        rows[nice(m)] = {METRIC[k][0]: f"{d[k].mean():.{METRIC[k][1]}f} ± {d[k].std():.{METRIC[k][1]}f}" for k in metrics}
    return pd.DataFrame(rows).T


def holm(ps):
    o, adj, run = np.argsort(ps), np.empty(len(ps)), 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, ps[i] * (len(ps) - r)))
        adj[i] = run
    return adj


def p_text(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def tests(long, metrics):
    rows = []
    for k in metrics:
        w = long.pivot(index="case", columns="method", values=k)[order(long.method.unique())].dropna()
        if len(w) < 6 or w.shape[1] < 2:
            continue
        fr = stats.friedmanchisquare(*[w[c] for c in w]).pvalue if w.shape[1] > 2 else float("nan")
        pairs = list(itertools.combinations(w.columns, 2))
        ps = [stats.wilcoxon(w[b], w[a]).pvalue if (w[b] != w[a]).any() else 1.0 for a, b in pairs]
        for (a, b), p in zip(pairs, holm(ps)):
            d = (w[b] - w[a]).to_numpy()
            boot = np.random.default_rng(0).choice(d, (10000, len(d))).mean(1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            n, up = METRIC[k][1], METRIC[k][2]
            rows.append({"Metric": METRIC[k][0], "Comparison": f"{nice(b)} − {nice(a)}",
                         "Mean difference": f"{d.mean():+.{n}f}", "95 % CI": f"[{lo:+.{n}f}, {hi:+.{n}f}]",
                         f"{'Second'} wins": f"{int((d * up > 0).sum())}/{len(d)}",
                         "p (Holm)": p_text(p), "Friedman p": p_text(fr) if fr == fr else "-"})
    df = pd.DataFrame(rows)
    return df.rename(columns={"Second wins": "First-named model better in"}).set_index("Metric") if len(df) else df


# ── 1. SynthRAD leaderboard: 30 unseen brain patients ────────────────────────
rows = []
for f in sorted(glob.glob(f"{HERE}/leaderboard/*.json")):
    name, c = os.path.basename(f)[:-5], json.load(open(f))["case"]
    held = name.endswith("_holdout")        # Stage 2 models get their own table
    for i in range(30):         # 0-29 brain; 30-59 are pelvis cases that were never submitted
        rows.append({"models": "holdout" if held else "original", "method": name.removesuffix("_holdout"),
                     "case": i, "centre": "ABC"[i // 10],
                     "mae_hu": c["mae"][str(i)], "psnr_db": c["psnr"][str(i)], "ssim": c["ssim"][str(i)]})
all_lb = pd.DataFrame(rows)
all_lb.to_csv(f"{OUT}/leaderboard_long.csv", index=False)
M3 = ["mae_hu", "psnr_db", "ssim"]
for which, lb in all_lb.groupby("models", sort=False):
    who = "models trained on all 180 patients" if which == "original" else "Stage 2 models, equal training, 130 patients"
    emit(summary(lb, M3), f"T1_{which}_leaderboard", f"Table 1 ({which}). SynthRAD2023 Task 1 validation, brain, "
         f"n = 30 unseen patients, official evaluation ({who})", tex=True)
    emit(tests(lb, M3), f"T1_{which}_leaderboard_tests", f"Table 1b ({which}). Significance tests, leaderboard")
    cen = {f"Centre {c}": {nice(m): f"{g.mae_hu.mean():.1f} ± {g.mae_hu.std():.1f}" for m, g in d.groupby("method")}
           for c, d in lb.groupby("centre")}
    emit(pd.DataFrame(cen).T[[nice(m) for m in order(lb.method.unique())]], f"T1_{which}_leaderboard_centres",
         f"Table 1c ({which}). MAE (HU) by centre (assumes the platform lists cases alphabetically)")

# ── 2. the 36 patients with a real CT, one block per tag ─────────────────────
for p in sorted(glob.glob(f"{C.OUT}/*/image_metrics.csv")):
    tag = os.path.basename(os.path.dirname(p))
    d = pd.read_csv(p)
    if d.method.nunique() == 0:
        continue
    held = tag == "holdout"
    note = "held-out patients, never used in training" if held else "TRAINING patients, seen by the models: do not call this a test result"
    keys = [k for k in METRIC if k in d.columns]
    emit(summary(d, keys), f"T2_{tag}_image", f"Table 2 ({tag}). Image metrics, n = {d.case.nunique()} ({note})", tex=held)
    emit(tests(d, ["mae_hu", "psnr_db", "ssim", "mae_bone_hu", "bone_dice"]), f"T2_{tag}_image_tests",
         f"Table 2b ({tag}). Significance tests, image metrics")
    q = f"{C.OUT}/{tag}/dice_hd95.csv"
    if os.path.exists(q):
        s = pd.read_csv(q)
        per = s.groupby(["method", "case"], as_index=False)[["dice", "hd95_mm"]].mean()
        t = summary(per, ["dice", "hd95_mm"])
        miss = s[s.synthetic_voxels == 0].groupby("method").size()
        t["Structures missed"] = [f"{int(miss.get(m, 0))}/{int((s.method == m).sum())}" for m in order(s.method.unique())]
        emit(t, f"T3_{tag}_dice", f"Table 3 ({tag}). TotalSegmentator brain structures, patient means, "
             f"n = {per.case.nunique()} ({note})", tex=held)
        emit(tests(per, ["dice", "hd95_mm"]), f"T3_{tag}_dice_tests", f"Table 3b ({tag}). Significance tests, Dice and HD95")
        g = s.groupby(["structure", "method"]).dice.agg(["mean", "std"]).apply(lambda r: f"{r['mean']:.3f} ± {r['std']:.3f}", axis=1)
        g = g.unstack()[order(s.method.unique())].rename(columns=nice)
        emit(g, f"T3_{tag}_structures", f"Table 3c ({tag}). Dice per structure")

    q = f"{C.OUT}/{tag}/diffusion_steps.csv"
    if os.path.exists(q):
        g = pd.read_csv(q).groupby("steps")[["mae_hu", "psnr_db", "ssim", "mae_bone_hu", "seconds"]].agg(["mean", "std"])
        t = pd.DataFrame({k: [f"{a:.{n}f} ± {b:.{n}f}" for a, b in zip(g[c]["mean"], g[c]["std"])]
                          for k, c, n in [("MAE (HU)", "mae_hu", 1), ("PSNR (dB)", "psnr_db", 2), ("SSIM", "ssim", 3),
                                          ("Bone MAE (HU)", "mae_bone_hu", 1), ("Seconds per scan", "seconds", 1)]}, index=g.index)
        emit(t, f"T5_{tag}_steps", f"Table 5 ({tag}). Diffusion: number of DDIM steps, n = {pd.read_csv(q).case.nunique()}")
    q = f"{C.OUT}/{tag}/diffusion_seeds.csv"
    if os.path.exists(q):
        s = pd.read_csv(q)
        one = s[~s.seed.astype(str).str.startswith("mean")]
        avg = s[s.seed.astype(str).str.startswith("mean")]
        sd = one.groupby("case")[M3].std().mean()
        t = pd.DataFrame({METRIC[k][0]: [f"{one.groupby('case')[k].mean().mean():.{METRIC[k][1]}f}",
                                         f"{sd[k]:.{METRIC[k][1] + 1}f}", f"{avg[k].mean():.{METRIC[k][1]}f}"] for k in M3},
                         index=["One sample", "SD between seeds", "Mean of all samples"])
        rho = pd.read_csv(f"{C.OUT}/{tag}/diffusion_uncertainty.csv").groupby("case").spearman_case.first()
        emit(t, f"T6_{tag}_seeds", f"Table 6 ({tag}). Diffusion: random seeds, n = {s.case.nunique()}. Spearman correlation "
             f"between seed SD and absolute error: {rho.mean():.2f} (range {rho.min():.2f} to {rho.max():.2f})")

p = f"{C.OUT}/benchmark.csv"
if os.path.exists(p):
    b = pd.read_csv(p)
    b["Model"] = [nice(m) + (f", {n} steps" if m == "diffusion" else "") for m, n in zip(b.model, b.network_passes)]
    b = b[["Model", "precision", "params_M", "GFLOPs_per_slice", "ms_per_slice_batch1", "seconds_per_scan", "peak_memory_GB"]]
    b.columns = ["Model", "Precision", "Parameters (M)", "GFLOPs / slice", "ms / slice", "s / scan", "Peak memory (GB)"]
    emit(b.set_index("Model"), "T4_compute", f"Table 4. Compute cost on one {pd.read_csv(p).gpu.iloc[0]}", tex=True)

open(f"{OUT}/results.md", "w", encoding="utf-8").write("\n".join(md))
print("\n".join(md))
print(f"\nSaved in {OUT}")
