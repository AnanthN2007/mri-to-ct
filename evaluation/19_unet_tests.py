"""
19_unet_tests.py - every test the other models had, for the new U-Net. Each stage is a separate command and can be
repeated. Existing result files are only read, never changed. UNET_TRY=1 runs everything on a few patients with an
untrained network, in its own folder, to prove that the whole chain works.

COMPARISONS FIXED BEFORE TRAINING
  External patients (60, none left out): U-Net against Pix2Pix, CycleGAN, diffusion 1x100 and diffusion 4x25 for whole-
  mask MAE, MAE inside the head, mean Dice of 16 structures and path-length error (centre target, own outline).
  Paired Wilcoxon, Holm over the 4 comparisons within each measure, bootstrap 95 % interval. Everything else is
  secondary. The result is reported whichever way it falls.

Stages: volumes metrics regions path head dice curve speed data compare pictures bundle
"""
import glob
import importlib
import io
import json
import multiprocessing as mp
import os
import shutil
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

STAGE = sys.argv[1]
TRY = os.environ.get("UNET_TRY") == "1"
import config as C  # noqa: E402

M = "unet_try" if TRY else "unet"
OUT = f"{C.OUT}/{M}"
RUN = os.environ.get("UNET_RUN", f"{C.OUT}/training/unet_clean/unet")
R = importlib.import_module("15_reviewer_checks")          # also loads 13 and 11
E, X = R.E, R.X
os.makedirs(OUT, exist_ok=True)
EXTERNAL = X.cases()[:3] if TRY else X.cases()
KEEP = ["MEN_sub-03", "CVD_sub-06", "MEN_sub-17", "VS_sub-04", "VS_sub-13", "MEN_sub-12", "CVD_sub-12", "VS_sub-08"]


def train36():
    c = sorted(os.path.basename(p)[4:-7] for p in glob.glob(f"{C.OUT}/original/volumes_test36/pix2pix/sct_*.nii.gz"))
    return c[:2] if TRY else c


def val30():
    c = sorted(d for d in os.listdir(C.TASK1_VAL) if os.path.exists(f"{C.TASK1_VAL}/{d}/mr.nii.gz") and os.path.exists(f"{C.TASK1_VAL}/{d}/mask.nii.gz"))
    return c[:1] if TRY else c


ext_vol = lambda c: X.vol(M, c)
train_vol = lambda c: f"{OUT}/volumes_test36/{c}.nii.gz"
val_vol = lambda c: f"{OUT}/volumes_val/{c}.nii.gz"


def pool(fn, jobs, workers=None):
    with ProcessPoolExecutor(workers or min(C.WORKERS, 6), mp_context=mp.get_context("fork")) as ex:
        for i, r in enumerate(ex.map(fn, jobs), 1):
            if i % 10 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)}", flush=True)
            yield r


def write(rows, name, expect):
    d = pd.concat(rows) if isinstance(rows[0], pd.DataFrame) else pd.DataFrame(rows)
    if "method" in d:
        d["method"] = "unet"
    n = d.case.nunique()
    d.to_csv(f"{OUT}/{name}", index=False)
    print(f"{name}: {len(d)} rows, {n} patients")
    if n != expect:
        raise SystemExit(f"{name}: expected {expect} patients, found {n}")


def make(net, folder, case, path):
    from svara import core
    if os.path.exists(path):
        return
    d = core.load_case(folder)
    v = core.synthesize("unet", net, d, case)
    if not np.isfinite(v).all():
        v = core.synthesize("unet", net, d, case, amp=False)
    if not np.isfinite(v).all():
        raise SystemExit(f"{case}: NaN in the output")
    if v.max() < 800:
        print(f"  WARNING {case}: brightest voxel only {v.max():.0f} HU", flush=True)
    twin = {ext_vol(case): X.vol("pix2pix", case), train_vol(case): f"{C.OUT}/original/volumes_test36/pix2pix/sct_{case}.nii.gz"}.get(path)
    if TRY and twin:                                       # give the later steps a realistic volume to work on
        v = E.ras(twin)
    core.save_like(v, d["ref"], path)


def network():
    import torch
    import unet_model
    from svara import core
    if core.DEVICE == "cuda" and "A100" not in core.gpu_name():
        raise SystemExit(f"Not on an A100 (found {core.gpu_name()})")
    if TRY:
        torch.manual_seed(0)
        return unet_model.UNet().to(core.DEVICE).eval(), 0
    done = json.load(open(f"{RUN}/finished.json"))
    net, epoch = unet_model.load(f"{RUN}/epoch_{done['epochs']}.pth", core.DEVICE)
    if epoch != done["epochs"]:
        raise SystemExit(f"checkpoint says epoch {epoch}, expected {done['epochs']}")
    return net, epoch


def volumes():
    net, epoch = network()
    print(f"U-Net epoch {epoch}", flush=True)
    for name, cases, folder, path in (("external", EXTERNAL, X.DATA, ext_vol), ("training", train36(), C.TASK1, train_vol), ("leaderboard", val30(), C.TASK1_VAL, val_vol)):
        for c in cases:
            make(net, f"{folder}/{c}", c, path(c))
        n = sum(os.path.exists(path(c)) for c in cases)
        print(f"  {name}: {n} of {len(cases)} volumes", flush=True)
    z = f"{OUT}/unet_leaderboard.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_STORED) as f:
        for c in val30():
            f.write(val_vol(c), f"{c}.nii.gz")


def score_train(case):
    from svara import metrics
    d = f"{C.TASK1}/{case}"
    ct, m, v = E.ras(f"{d}/ct.nii.gz"), E.ras(f"{d}/mask.nii.gz") > 0.5, E.ras(train_vol(case))
    return {"method": "unet", "case": case, "centre": case[2], **metrics.image_metrics(ct, v, m)}


def metrics_stage():
    X.MAIN, X.SPLITS, X.SINGLES = [M], [], []
    write([r for rs in pool(X.score_one, EXTERNAL) for r in rs], "metrics.csv", len(EXTERNAL))
    write(list(pool(score_train, train36())), "metrics_training36.csv", len(train36()))


def regions():
    E.METHODS = [M]
    write([r for rs in pool(E.one, EXTERNAL) for r in rs], "error_regions.csv", len(EXTERNAL))


def path():
    P = importlib.import_module("14_path_length")
    P.E.METHODS = [M]
    write(list(pool(P.one, EXTERNAL)), "path_length.csv.gz", len(EXTERNAL))


def head():
    where = {"external": (X.DATA, ext_vol), "training": (C.TASK1, train_vol)}
    R.paths = lambda job: (f"{where[job[0]][0]}/{job[1]}", {M: where[job[0]][1](job[1])})
    jobs = [("training", c) for c in train36()] + [("external", c) for c in EXTERNAL]
    write([r for rs in pool(R.one, jobs) for r in rs if r["method"] == M], "reviewer_checks.csv", len(jobs))


def dice():
    real = {"external": lambda c: f"{X.OUT}/seg/real/{c}", "training": lambda c: f"{C.OUT}/real_ct_test36/seg/{c}"}
    for name, cases, vol, f in (("external", EXTERNAL, ext_vol, "dice_hd95.csv"), ("training", train36(), train_vol, "dice_hd95_training36.csv")):
        jobs = []
        for i, c in enumerate(cases, 1):
            if not glob.glob(f"{real[name](c)}/*.nii.gz"):
                raise SystemExit(f"no segmentation of the real CT for {c}")
            fd = f"{OUT}/seg_{name}/{c}"
            if not X.segment(vol(c), fd):
                raise SystemExit(f"segmentation failed for {c}")
            jobs.append((M, c, real[name](c), fd))
            print(f"  {name} {i}/{len(cases)} {c}", flush=True)
        write([r for rs in pool(X.compare, jobs) for r in rs], f, len(cases))


def curve():
    """Error of the saved epochs on the same 30 external and 12 training patients as for the other models."""
    import torch
    import unet_model
    from svara import core, metrics
    old = pd.read_csv(f"{C.OUT}/epoch_curve.csv")[["case", "set"]].drop_duplicates()
    patients = [(c, s, f"{X.DATA if s == 'external' else C.TASK1}/{c}") for c, s in old.itertuples(index=False)]
    files = {int(os.path.basename(p)[6:-4]): p for p in glob.glob(f"{RUN}/epoch_*.pth")}
    if TRY:
        patients, files = patients[:2], {0: None}
    rows = []
    for e in sorted(files):
        net = network()[0] if TRY else unet_model.load(files[e], core.DEVICE)[0]
        for c, s, folder in patients:
            d = core.load_case(folder, with_ct=True)
            v = core.synthesize("unet", net, d, c)
            m, ct = d["mask"], d["ct"]
            rows.append({"model": "unet", "epoch": e, "stored_epoch": e, "case": c, "set": s, "mae_hu": metrics.mae(ct, v, m),
                         "psnr_db": metrics.psnr(ct, v, m), "mae_bone_hu": metrics.mae(ct, v, m & (ct > metrics.BONE))})
        print(f"  epoch {e} done", flush=True)
        del net
        if core.DEVICE == "cuda":
            torch.cuda.empty_cache()
    write(rows, "epoch_curve.csv", len(patients))


def speed():
    import torch
    from torch.utils.flop_counter import FlopCounterMode
    from svara import core
    net, epoch = network()
    x = torch.randn(1, 1, 256, 256, device=core.DEVICE)
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        net(x)
    b, sync = torch.randn(C.BATCH, 1, 256, 256, device=core.DEVICE), (torch.cuda.synchronize if core.DEVICE == "cuda" else lambda: None)
    times = []
    with torch.no_grad(), torch.autocast(core.DEVICE, enabled=core.DEVICE == "cuda"):
        for _ in range(3 if TRY else 30):
            sync(); t = time.perf_counter(); net(b); sync()
            times.append(time.perf_counter() - t)
    json.dump({"epoch": epoch, "params_M": round(sum(p.numel() for p in net.parameters()) / 1e6, 2), "GFLOPs_per_slice": round(fc.get_total_flops() / 1e9, 1),
               "seconds_per_scan_190_slices": round(float(np.median(times)) / C.BATCH * 190, 2), "gpu": core.gpu_name(), "note": "the GPU may have been shared at the time"},
              open(f"{OUT}/speed.json", "w"), indent=1)
    print(open(f"{OUT}/speed.json").read())


def data():
    """Slices for the paper's image figures: axial and coronal only, so no face profile."""
    jobs = [("external", c, f"{X.DATA}/{c}", ext_vol(c)) for c in (EXTERNAL if TRY else KEEP)]
    jobs += [("training", c, f"{C.TASK1}/{c}", train_vol(c)) for c in train36() if TRY or c in ("1BA012", "1BB002", "1BC004")]
    os.makedirs(f"{OUT}/slices", exist_ok=True)
    for kind, c, folder, p in jobs:
        if not os.path.exists(p):
            print(f"  WARNING no volume for {c}, skipped")
            continue
        m, v = E.ras(f"{folder}/mask.nii.gz") > 0.5, E.ras(p)
        lo, hi = X.bbox(m)
        zs = [q for q in (hi[2] - 45, hi[2] - 60, hi[2] - 75, hi[2] - 90, hi[2] - 105, hi[2] - 120) if q >= 0]
        ys = [int(lo[1] + q * (hi[1] - lo[1])) for q in (0.4, 0.5, 0.6)]
        np.savez_compressed(f"{OUT}/slices/{kind}_{c}.npz", axial_z=np.array(zs), coronal_y=np.array(ys), unet_axial=v[:, :, zs], unet_coronal=v[:, ys, :])
    print(f"{len(jobs)} slice files")


NAMES = {"pix2pix": "Pix2Pix", "cyclegan": "CycleGAN", "1x100": "Diffusion 1x100", "4x25": "Diffusion 4x25", "unet": "U-Net"}
MEASURES = [("mae_hu", "MAE, whole mask (HU)", 1, 1), ("mae_head", "MAE, inside the head (HU)", 1, 1), ("dice", "Mean Dice, 16 structures", 0, 3),
            ("wepl_own", "Path-length error, main test (mm)", 1, 2), ("mae_around", "MAE, air around the head (HU)", 1, 1), ("psnr_db", "PSNR (dB)", 0, 2),
            ("ssim", "SSIM", 0, 3), ("mae_bone_hu", "Bone MAE (HU)", 1, 1), ("me_bone_hu", "Bone bias (HU)", None, 1), ("hd95_mm", "HD95 (mm)", 1, 2),
            ("wepl_same", "Path-length error, same outline (mm)", 1, 2), ("wepl_low", "Path-length error, low target (mm)", 1, 2),
            ("sharpness_ratio_inplane", "Sharpness, in plane (1 = real CT)", None, 3), ("far_percent_above_-900", "Invented objects in far air (%)", 1, 1)]


def table():
    both = lambda f: pd.concat([pd.read_csv(f"{X.OUT}/{f}"), pd.read_csv(f"{OUT}/{f}")], ignore_index=True)
    a = both("metrics.csv").merge(both("error_regions.csv")[["case", "method", "mae_head", "mae_around"]], how="left")
    s = both("dice_hd95.csv").groupby(["case", "method"])[["dice", "hd95_mm"]].mean().reset_index()
    w = both("path_length.csv.gz")
    g = lambda t, c, n: w[(w.target == t) & (w.contour == c)].groupby(["case", "method"]).abs_mm.mean().rename(n).reset_index()
    q = both("reviewer_checks.csv").query("data == 'external'")[["case", "method", "far_percent_above_-900", "skin_minus_ct_radius_mm"]]
    for t in (s, g("centre", "own", "wepl_own"), g("centre", "same", "wepl_same"), g("low", "own", "wepl_low"), q):
        a = a.merge(t, how="left", on=["case", "method"])
    return a[a.method.isin(NAMES) & a.case.isin(EXTERNAL)]


def compare():
    from scipy.stats import wilcoxon
    a = table()
    a.to_csv(f"{OUT}/all_models_per_patient.csv", index=False)
    lines = [f"# U-Net results ({'TRIAL, meaningless numbers' if TRY else 'final'})", "", f"External patients: {a.case.nunique()}. Mean ± SD; best in bold.", "",
             "| Measure | " + " | ".join(NAMES.values()) + " |", "| --- |" + " --- |" * len(NAMES)]
    tests = []
    for k, label, lower, dp in MEASURES:
        p = a.pivot(index="case", columns="method", values=k)[list(NAMES)]
        if p.isna().any().any():
            raise SystemExit(f"{k}: missing values for {p.columns[p.isna().any()].tolist()}")
        m = p.mean()
        best = None if lower is None else (m.idxmin() if lower else m.idxmax())
        lines.append(f"| {label} | " + " | ".join(("**%s**" if c == best else "%s") % f"{m[c]:.{dp}f} ± {p[c].std():.{dp}f}" for c in NAMES) + " |")
        rows = []
        for b in ("pix2pix", "cyclegan", "1x100", "4x25"):
            d = (p["unet"] - p[b]).values
            bs = np.random.default_rng(0).choice(d, (10000, len(d))).mean(1)
            rows.append({"measure": label, "main": k in ("mae_hu", "mae_head", "dice", "wepl_own"), "comparison": f"U-Net minus {NAMES[b]}", "difference": d.mean(),
                         "ci_low": np.percentile(bs, 2.5), "ci_high": np.percentile(bs, 97.5), "p": wilcoxon(d).pvalue if np.any(d) else 1.0,
                         "unet_better_in": "" if lower is None else int(((d < 0) if lower else (d > 0)).sum()), "n": len(d)})
        o, run = np.argsort([r["p"] for r in rows]), 0
        for i, j in enumerate(o):
            run = max(run, (len(rows) - i) * rows[j]["p"])
            rows[j]["p_holm"] = min(run, 1)
        tests += rows
    t = pd.DataFrame(tests)
    t.to_csv(f"{OUT}/tests.csv", index=False)
    lines += ["", "## Main comparisons (fixed before training)", "", "| Measure | Comparison | Difference (95% CI) | U-Net better in | p (Holm) |", "| --- | --- | --- | --- | --- |"]
    for r in t[t.main].itertuples():
        lines.append(f"| {r.measure} | {r.comparison} | {r.difference:.3g} ({r.ci_low:.3g} to {r.ci_high:.3g}) | {r.unet_better_in}/{r.n} | {r.p_holm:.2g} |")
    tr = pd.read_csv(f"{OUT}/metrics_training36.csv")
    old = pd.read_csv(f"{C.OUT}/original/image_metrics.csv")
    j = pd.concat([old[old.case.isin(tr.case)], tr]).groupby("method")[["mae_hu", "psnr_db", "ssim", "mae_bone_hu", "bone_dice"]].mean().round(3)
    d1, d2 = pd.read_csv(f"{C.OUT}/original/dice_hd95.csv"), pd.read_csv(f"{OUT}/dice_hd95_training36.csv")
    j = j.join(pd.concat([d1[d1.case.isin(tr.case)], d2]).groupby("method")[["dice", "hd95_mm"]].mean().round(3))
    lines += ["", f"## {len(tr)} SynthRAD patients that were in the training data (not a test result)", "", "| Method | " + " | ".join(j.columns) + " |", "| --- |" + " --- |" * len(j.columns)]
    lines += [f"| {i} | " + " | ".join(str(v) for v in r) + " |" for i, r in zip(j.index, j.values)]
    ec = pd.read_csv(f"{OUT}/epoch_curve.csv").groupby(["set", "epoch"]).mae_hu.mean().unstack(0).round(1)
    lines += ["", "## MAE (HU) by training epoch", "", "| Epoch | " + " | ".join(ec.columns) + " |", "| --- |" + " --- |" * len(ec.columns)]
    lines += [f"| {i} | " + " | ".join(str(v) for v in r) + " |" for i, r in zip(ec.index, ec.values)]
    open(f"{OUT}/RESULTS.md", "w").write("\n".join(lines) + "\n")
    print("compare: written RESULTS.md, tests.csv, all_models_per_patient.csv (numbers are in the files)")


def pictures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    a = table()
    fig, ax = plt.subplots(1, 4, figsize=(15, 4.2))
    for q, (k, label, lower, _) in zip(ax, MEASURES[:4]):
        p = a.pivot(index="case", columns="method", values=k)[list(NAMES)]
        q.boxplot([p[c] for c in NAMES], showmeans=True)
        q.set_xticks(range(1, len(NAMES) + 1), NAMES.values(), rotation=35, ha="right")
        q.set_title(label + (" (lower = better)" if lower else " (higher = better)"), fontsize=9)
    fig.tight_layout(); fig.savefig(f"{OUT}/overview.png", dpi=110); plt.close(fig)
    show = [c for c in KEEP if c in EXTERNAL][:6] or EXTERNAL[:2]
    fig, ax = plt.subplots(len(show), 5, figsize=(14, 2.9 * len(show)), squeeze=False)
    for r, c in zip(ax, show):
        f = f"{X.DATA}/{c}"
        m, ct, mr, v, w = E.ras(f"{f}/mask.nii.gz") > 0.5, E.ras(f"{f}/ct.nii.gz"), E.ras(f"{f}/mr.nii.gz"), E.ras(ext_vol(c)), E.ras(X.vol("4x25", c))
        z = X.bbox(m)[1][2] - 75
        cut = lambda g: np.where(m, g, -1000)[:, :, z].T
        for q, (g, kw, t) in zip(r, [(mr[:, :, z].T, dict(cmap="gray", vmax=np.percentile(mr[m], 99)), f"{c} MR"), (cut(ct), dict(cmap="gray", vmin=-1000, vmax=1500), "real CT"),
                                     (cut(v), dict(cmap="gray", vmin=-1000, vmax=1500), "U-Net"), (np.where(m, v - ct, 0)[:, :, z].T, dict(cmap="RdBu_r", vmin=-600, vmax=600), "U-Net minus real CT"),
                                     (np.where(m, w - ct, 0)[:, :, z].T, dict(cmap="RdBu_r", vmin=-600, vmax=600), "Diffusion 4x25 minus real CT")]):
            q.imshow(g, origin="lower", **kw); q.set_title(t, fontsize=9); q.axis("off")
    fig.tight_layout(); fig.savefig(f"{OUT}/examples.png", dpi=80); plt.close(fig)
    print("pictures written")


def bundle():
    dst = f"{OUT}/trial_bundle" if TRY else os.path.expanduser("~/svara_unet_results")
    shutil.rmtree(dst, ignore_errors=True)
    os.makedirs(dst)
    have = []
    with zipfile.ZipFile(f"{dst}/send_to_claude.zip", "w", zipfile.ZIP_DEFLATED) as f:
        for p in sorted(glob.glob(f"{OUT}/*.*") + glob.glob(f"{OUT}/slices/*.npz")):
            if p.endswith((".csv", ".gz", ".md", ".png", ".json", ".npz", ".txt")):
                f.write(p, os.path.relpath(p, OUT)); have.append(os.path.basename(p))
        for p in glob.glob(f"{RUN}/*.csv") + glob.glob(f"{RUN}/*.json") + glob.glob(f"{C.OUT}/logs/unet_job.log"):
            f.write(p, f"training/{os.path.basename(p)}")
        for p in ("unet_model.py", "18_train_unet.py", "19_unet_tests.py", "run_unet.sh"):
            f.write(os.path.join(os.path.dirname(os.path.abspath(__file__)), p), f"code/{p}")
    for p in ("RESULTS.md", "STATUS.txt", "overview.png", "examples.png", "unet_leaderboard.zip"):
        if os.path.exists(f"{OUT}/{p}"):
            shutil.copy(f"{OUT}/{p}", dst)
    need = ["metrics.csv", "metrics_training36.csv", "error_regions.csv", "path_length.csv.gz", "reviewer_checks.csv", "dice_hd95.csv", "dice_hd95_training36.csv",
            "epoch_curve.csv", "speed.json", "all_models_per_patient.csv", "tests.csv", "RESULTS.md", "overview.png", "examples.png"]
    miss = [n for n in need if n not in have]
    print(f"bundle: {dst}  {sum(os.path.getsize(p) for p in glob.glob(dst + '/*')) / 1e6:.0f} MB  missing: {miss or 'nothing'}")
    if miss:
        raise SystemExit(1)


{"volumes": volumes, "metrics": metrics_stage, "regions": regions, "path": path, "head": head, "dice": dice, "curve": curve, "speed": speed,
 "data": data, "compare": compare, "pictures": pictures, "bundle": bundle}[STAGE]()
