"""
11_external.py - external test on the open Paired Head CT-MRI dataset (Zenodo 17486320).
None of these patients were seen in training. The checkpoints are used as they are.

  python 11_external.py prepare   CPU: 1 mm grid, head mask and crop matched to SynthRAD, QC pictures
  python 11_external.py run       GPU: Pix2Pix, CycleGAN, Diffusion, ensemble, step-budget settings
  python 11_external.py score     CPU: HU metrics, sharpness, uncertainty vs error (writes CSV only)
  python 11_external.py dice      GPU: TotalSegmentator Dice / HD95 (writes CSV only)
Finished files are skipped, so every command can be repeated.
Scores are never printed: look at qc/*.jpg and fix the exclusion list BEFORE opening the CSV files.
Add --smoke to any stage for a quick test on the 'peek' patient (own output folder, few steps).
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

import config as C

ap = argparse.ArgumentParser()
ap.add_argument("stage", choices=["prepare", "run", "score", "dice"])
ap.add_argument("--smoke", action="store_true")
args = ap.parse_args()

EXT = f"{C.ROOT}/external"
RAW = f"{EXT}/peek" if args.smoke else f"{EXT}/raw"
DATA = f"{EXT}/prepared_smoke" if args.smoke else f"{EXT}/prepared"
OUT = f"{C.OUT}/external_smoke" if args.smoke else f"{C.OUT}/external"
EXPECTED = 1 if args.smoke else 60
SETTINGS = [(1, 4), (2, 2)] if args.smoke else [(1, 100), (4, 25), (10, 10), (2, 50)]
FULL = f"1x{SETTINGS[0][1]}"                                   # the plain diffusion result
MAIN = ["pix2pix", "cyclegan", FULL, "ensemble"]
SPLITS = [f"{r}x{s}" for r, s in SETTINGS[1:]]
SINGLES = [f"1x{s}" for _, s in SETTINGS[1:]]


def cases():
    """Prepared patients, taking the groups in turn so that a partial run stays balanced."""
    groups = {}
    for p in sorted(glob.glob(f"{DATA}/*/mask.nii.gz")):
        c = os.path.basename(os.path.dirname(p))
        groups.setdefault(c.split("_")[0], []).append(c)
    longest = max((len(v) for v in groups.values()), default=0)
    out = [v[i] for i in range(longest) for _, v in sorted(groups.items()) if i < len(v)]
    if not out:
        raise SystemExit(f"No prepared patients in {DATA}. Run the prepare stage first.")
    return out


def vol(method, case):
    return f"{OUT}/{method}/{case}.nii.gz"


# ── prepare ──────────────────────────────────────────────────────────────────
def synthrad_mask(mr):
    """SynthRAD2023's own MR mask, step by step as in segment() of
    github.com/SynthRAD2023/preprocessing/pre_process_tools.py (1 mm grid, RAS array in and out)."""
    if f"{EXT}/_pylib" not in sys.path:
        sys.path.append(f"{EXT}/_pylib")
    import SimpleITK as sitk
    p = 24                                                   # room for the dilations at the volume edge
    im = sitk.GetImageFromArray(np.pad(mr.astype(np.float32), p).transpose(2, 1, 0))
    m = sitk.OtsuThreshold(sitk.InvertIntensity(im))
    m = sitk.BinaryDilate(m, (10, 10, 1))
    m = sitk.RelabelComponent(sitk.ConnectedComponent(m), sortByObjectSize=True) == 1
    m = sitk.BinaryMorphologicalClosing(m, (12, 12, 12))
    m = sitk.BinaryDilate(m, (10, 10, 0))
    m = sitk.BinaryFillhole(m)
    return sitk.GetArrayFromImage(m).transpose(2, 1, 0)[p:-p, p:-p, p:-p] > 0


def outline(mr):
    """Undilated head outline, used only to check that MR and CT line up."""
    from skimage.filters import threshold_otsu
    s = ndi.gaussian_filter(mr.astype(np.float32), 1.0)
    v = s[s > 0]
    v = v[v < np.percentile(v, 99.5)]
    m = ndi.binary_opening(s > 0.4 * threshold_otsu(v))      # light: the scalp is only a few mm thick
    m = np.pad(m, 8)
    m = ndi.binary_closing(m, iterations=6)                  # bridges the dark skull between scalp and brain
    m = ndi.binary_fill_holes(m)
    m = ndi.binary_opening(m, iterations=3)[8:-8, 8:-8, 8:-8]
    lab, n = ndi.label(m)
    if n == 0:
        raise ValueError("no head found")
    m = lab == 1 + int(np.argmax(np.bincount(lab.ravel())[1:]))
    m = ndi.binary_fill_holes(m)
    for z in range(m.shape[2]):
        m[:, :, z] = ndi.binary_fill_holes(m[:, :, z])
    return m


def bbox(m):
    i = np.argwhere(m)
    return i.min(0), i.max(0) + 1


def dice(a, b):
    return 2.0 * np.logical_and(a, b).sum() / max(a.sum() + b.sum(), 1)


def calib_one(folder):
    mr = nib.as_closest_canonical(nib.load(f"{folder}/mr.nii.gz")).get_fdata(dtype=np.float32)
    mask = nib.as_closest_canonical(nib.load(f"{folder}/mask.nii.gz")).get_fdata(dtype=np.float32) > 0.5
    lo, hi = bbox(mask)
    return {"case": os.path.basename(folder), "size": (hi - lo).tolist(), "dice": float(dice(synthrad_mask(mr), mask))}


def calibrate():
    """Check the mask code against SynthRAD's released masks and measure its head coverage."""
    path = f"{EXT}/mask_check.json"
    if os.path.exists(path):
        return json.load(open(path))
    ids = sorted(d for d in os.listdir(C.TASK1) if os.path.exists(f"{C.TASK1}/{d}/mask.nii.gz"))
    pick = [c for k in sorted({i[2] for i in ids}) for c in [i for i in ids if i[2] == k][::12][:5]]
    with ProcessPoolExecutor(C.WORKERS) as ex:
        r = list(ex.map(calib_one, [f"{C.TASK1}/{c}" for c in pick]))
    d = np.array([x["dice"] for x in r])
    cal = {"cases": pick, "mask_dice_median": round(float(np.median(d)), 3), "mask_dice_min": round(float(d.min()), 3),
           "mask_dice_by_centre": {k: round(float(np.median([v for v, c in zip(d, pick) if c[2] == k])), 3) for k in sorted({c[2] for c in pick})},
           "max_height": int(np.percentile([x["size"][2] for x in r], 90)),
           "size_median": np.median([x["size"] for x in r], 0).tolist()}
    json.dump(cal, open(path, "w"), indent=1)
    return cal


def to_1mm(img):
    img = nib.as_closest_canonical(img)
    z = np.array(img.header.get_zooms()[:3], float)
    a = np.squeeze(img.get_fdata(dtype=np.float32))
    aff = img.affine.copy()
    if np.all(np.abs(z - 0.5) < 0.01):            # exact 2x2x2 mean = linear interpolation at cell centres
        n = np.array(a.shape) // 2
        a = a[:2 * n[0], :2 * n[1], :2 * n[2]].reshape(n[0], 2, n[1], 2, n[2], 2).mean((1, 3, 5))
        aff[:3, 3] = (img.affine @ [0.5, 0.5, 0.5, 1])[:3]
        aff[:3, :3] *= 2
        return a.astype(np.float32), aff
    a = ndi.gaussian_filter(a, np.where(z < 0.9, 0.42 / z, 0))
    n = np.maximum(np.floor(np.array(a.shape) * z), 1).astype(int)
    out = ndi.affine_transform(a, np.diag(1 / z), offset=0.5 / z - 0.5, output_shape=tuple(n), order=1, mode="nearest")
    aff[:3, 3] = (img.affine @ np.r_[0.5 / z - 0.5, 1])[:3]
    aff[:3, :3] = img.affine[:3, :3] / z
    return out.astype(np.float32), aff


def find_raw():
    out = []
    for mr in sorted(glob.glob(f"{RAW}/**/CE-T1W.nii.gz", recursive=True)):
        if "__MACOSX" in mr:
            continue
        ct = os.path.join(os.path.dirname(mr), "CT-BRAIN.nii.gz")
        rel = os.path.relpath(mr, RAW).lower()
        grp = next((g for k, g in (("mening", "MEN"), ("schwan", "VS"), ("cerebro", "CVD"), ("pituit", "PIT")) if k in rel), "UNK")
        sub = next((x for x in os.path.relpath(mr, RAW).split(os.sep) if x.lower().startswith("sub")), os.path.basename(os.path.dirname(mr)))
        out.append((f"{grp}_{sub}", mr, ct))
    return out


def picture(case, mr, ct, mask, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    c = [int(x) for x in np.mean(bbox(mask), 0)]
    c[2] = int(bbox(mask)[1][2] - 60)
    fig, ax = plt.subplots(1, 4, figsize=(14, 3.8))
    top = np.percentile(mr[mask], 99)
    for a, (img, s, t) in zip(ax, [(mr, np.s_[:, :, c[2]], "axial"), (mr, np.s_[:, c[1], :], "coronal"),
                                   (mr, np.s_[c[0], :, :], "sagittal"), (ct, np.s_[c[0], :, :], "CT sagittal")]):
        a.imshow(img[s].T, cmap="gray", origin="lower", vmin=0 if img is mr else -200, vmax=top if img is mr else 1200)
        if img is mr:
            a.contour((ct[s] > 300).T, [0.5], colors="red", linewidths=0.6)
        a.contour(mask[s].T, [0.5], colors="cyan", linewidths=0.6)
        a.set_title(f"{case} {t}", fontsize=8)
        a.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def prep_one(job):
    (case, mrp, ctp), cal = job
    dst = f"{DATA}/{case}"
    if os.path.exists(f"{dst}/mask.nii.gz") and os.path.exists(f"{dst}/qc.json"):
        return json.load(open(f"{dst}/qc.json"))
    try:
        im, ic = nib.load(mrp), nib.load(ctp)
        if im.shape[:3] != ic.shape[:3] or not np.allclose(im.affine, ic.affine, atol=0.02):
            raise ValueError(f"MR and CT are not on the same grid: {im.shape} {ic.shape}")
        mr, aff = to_1mm(im)
        ct, _ = to_1mm(ic)
        ct = np.clip(ct, -1024, 3071)
        m = outline(mr)
        body = ndi.binary_opening(ct > -300, iterations=2)
        lab, n = ndi.label(body)
        body = ndi.binary_fill_holes(lab == 1 + int(np.argmax(np.bincount(lab.ravel())[1:]))) if n else body
        d_out, d_in = ndi.distance_transform_edt(~body), ndi.distance_transform_edt(body)
        edge = m & ~ndi.binary_erosion(m)
        hi = bbox(m)[1][2]
        upper = np.zeros_like(m)
        upper[:, :, max(0, hi - 90):hi] = True          # vault only: no face, neck or head rest
        gap = np.maximum(d_out, d_in)[edge & upper]
        mask = synthrad_mask(mr)
        lo, hi = bbox(mask)
        cut = max(lo[2], hi[2] - cal["max_height"])     # keep the coverage seen in training
        mask[:, :, :cut] = False
        lo, hi = bbox(mask)
        g = np.array([10, 10, 0])                       # crop() of the same SynthRAD code
        lo, hi = np.maximum(lo - g, 0), np.minimum(hi + g, mask.shape)
        s = tuple(slice(a, b) for a, b in zip(lo, hi))
        aff = aff.copy()
        aff[:3, 3] = (aff @ np.r_[lo, 1])[:3]
        mr, ct, mask = mr[s], ct[s], mask[s]
        os.makedirs(dst, exist_ok=True)
        os.makedirs(f"{OUT}/qc", exist_ok=True)
        nib.save(nib.Nifti1Image(mr, aff), f"{dst}/mr.nii.gz")
        nib.save(nib.Nifti1Image(np.rint(ct).astype(np.int16), aff), f"{dst}/ct.nii.gz")
        picture(case, mr, ct, mask, f"{OUT}/qc/{case}.jpg")
        q = {"case": case, "status": "ok", "source_spacing": [round(float(x), 3) for x in im.header.get_zooms()[:3]],
             "shape": list(mask.shape), "mask_litres": round(float(mask.sum()) / 1e6, 2),
             "outline_gap_median_mm": round(float(np.median(gap)), 1), "outline_gap_p95_mm": round(float(np.percentile(gap, 95)), 1),
             "ct_min": float(ct.min()), "ct_max": float(ct.max())}
        json.dump(q, open(f"{dst}/qc.json", "w"))
        nib.save(nib.Nifti1Image(mask.astype(np.uint8), aff), f"{dst}/mask.part.nii.gz")
        os.replace(f"{dst}/mask.part.nii.gz", f"{dst}/mask.nii.gz")
        return q
    except Exception as e:
        return {"case": case, "status": f"FAILED {type(e).__name__}: {e}"}


def prepare():
    cal = calibrate()
    print("SynthRAD mask code against its released masks:", {k: v for k, v in cal.items() if k != "cases"}, flush=True)
    if cal["mask_dice_median"] < 0.93:
        raise SystemExit("The head mask does not reproduce SynthRAD's own masks well enough, stopping.")
    raw = find_raw()
    print(f"{len(raw)} patients found in {RAW}")
    if len(raw) != EXPECTED:
        raise SystemExit(f"Expected {EXPECTED} patients.")
    os.makedirs(OUT, exist_ok=True)
    with ProcessPoolExecutor(C.WORKERS) as ex:
        rows = []
        for q in ex.map(prep_one, [(r, cal) for r in raw]):
            rows.append(q)
            print(" ", q, flush=True)
    pd.DataFrame(rows).to_csv(f"{OUT}/qc.csv", index=False)
    print(f"PREPARE OK: {sum(r['status'] == 'ok' for r in rows)} of {len(raw)}")


# ── run ──────────────────────────────────────────────────────────────────────
def run():
    import torch
    from svara import core
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    if "A100" not in gpu:
        raise SystemExit(f"Not on an A100 (found {gpu}). Set CUDA_DEVICE_ORDER=PCI_BUS_ID and CUDA_VISIBLE_DEVICES=2.")
    ids, errors = cases(), 0
    print(f"{len(ids)} patients on {gpu}", flush=True)

    def synth(model, net, d, case, **kw):
        v = core.synthesize(model, net, d, case, **kw)
        if not np.isfinite(v).all():
            print(f"  {case} {model}: NaN in mixed precision, repeating in full precision", flush=True)
            v = core.synthesize(model, net, d, case, amp=False, **kw)
            if not np.isfinite(v).all():
                raise ValueError("NaN in full precision too")
        if v.max() < 800:
            print(f"  WARNING {case} {model} {kw}: brightest voxel only {v.max():.0f} HU", flush=True)
        return v.astype(np.float64)

    def attempt(label, fn):
        nonlocal errors
        try:
            t = time.time()
            if fn():
                print(f"  {label}  {time.time() - t:.0f} s", flush=True)
        except Exception as e:
            errors += 1
            print(f"  ERROR {label}: {type(e).__name__}: {e}", flush=True)
            traceback.print_exc()
            torch.cuda.empty_cache()

    for model in ("pix2pix", "cyclegan"):
        net, epoch = core.load_net(model, C.checkpoint("original", model))
        print(f"{model} epoch {epoch}", flush=True)

        def one(case):
            if os.path.exists(vol(model, case)):
                return False
            d = core.load_case(f"{DATA}/{case}")
            core.save_like(synth(model, net, d, case), d["ref"], vol(model, case))
            return True
        for case in ids:
            attempt(f"{model} {case}", lambda: one(case))
        del net
        torch.cuda.empty_cache()

    net, epoch = core.load_net("diffusion", C.checkpoint("original", "diffusion"))
    print(f"diffusion epoch {epoch}", flush=True)

    def setting(case, runs, steps):
        name = f"{runs}x{steps}"
        need = [vol(name, case)] + ([vol(f"sd_{name}", case), vol(f"1x{steps}", case)] if runs > 1 else [])
        if all(os.path.exists(p) for p in need):
            return False
        d, mean, m2 = core.load_case(f"{DATA}/{case}"), 0.0, 0.0
        for seed in range(runs):
            v = synth("diffusion", net, d, case, steps=steps, seed=seed)
            if seed == 0:
                first = v
            delta = v - mean
            mean = mean + delta / (seed + 1)
            m2 = m2 + delta * (v - mean)
        core.save_like(mean, d["ref"], vol(name, case))
        if runs > 1:
            core.save_like(first, d["ref"], vol(f"1x{steps}", case))
            core.save_like(np.sqrt(m2 / (runs - 1)), d["ref"], vol(f"sd_{name}", case), np.float32)
        return True

    def ensemble(case):
        if os.path.exists(vol("ensemble", case)):
            return False
        a, b = (nib.as_closest_canonical(nib.load(vol(m, case))).get_fdata() for m in ("cyclegan", FULL))
        core.save_like((a + b) / 2, nib.load(f"{DATA}/{case}/mr.nii.gz"), vol("ensemble", case))
        return True

    for i, case in enumerate(ids, 1):
        for r, s in SETTINGS:
            attempt(f"{i}/{len(ids)} {case} {r}x{s}", lambda: setting(case, r, s))
        attempt(f"{i}/{len(ids)} {case} ensemble", lambda: ensemble(case))
    print(f"RUN finished with {errors} errors", flush=True)
    sys.exit(1 if errors else 0)


# ── score ────────────────────────────────────────────────────────────────────
def score_one(case):
    from scipy.stats import spearmanr
    from svara import metrics
    ras = lambda p: nib.as_closest_canonical(nib.load(p)).get_fdata(dtype=np.float32)
    ct, mask = ras(f"{DATA}/{case}/ct.nii.gz"), ras(f"{DATA}/{case}/mask.nii.gz") > 0.5
    inner = ndi.binary_erosion(mask, iterations=2)

    def rough(v, axis):                       # mean absolute step between neighbouring voxels
        v = np.clip(v, -1000, 2000)
        return float(np.abs(np.diff(v, axis=axis, append=np.take(v, [-1], axis)))[inner].mean(dtype=np.float64))
    ref_xy, ref_z = (rough(ct, 0) + rough(ct, 1)) / 2, rough(ct, 2)
    rows = []
    for m in dict.fromkeys(MAIN + SPLITS + SINGLES):
        if not os.path.exists(vol(m, case)):
            continue
        v = ras(vol(m, case))
        row = {"case": case, "group": case.split("_")[0], "method": m, **metrics.image_metrics(ct, v, mask),
               "sharpness_ratio_inplane": (rough(v, 0) + rough(v, 1)) / 2 / ref_xy,
               "sharpness_ratio_between_slices": rough(v, 2) / ref_z}
        if os.path.exists(vol(f"sd_{m}", case)):
            sd, err = ras(vol(f"sd_{m}", case))[mask], np.abs(v - ct)[mask]
            pick = np.random.default_rng(0).choice(sd.size, min(200_000, sd.size), replace=False)
            row["mean_sd_hu"] = float(sd.mean(dtype=np.float64))
            row["sd_error_spearman"] = float(spearmanr(sd[pick], err[pick]).statistic)
        rows.append(row)
    return rows


def score():
    ids, rows = cases(), []
    with ProcessPoolExecutor(C.WORKERS) as ex:
        for i, r in enumerate(ex.map(score_one, ids), 1):
            rows += r
            print(f"  scored {i}/{len(ids)}", flush=True)
    pd.DataFrame(rows).to_csv(f"{OUT}/metrics.csv", index=False)
    print(f"SCORE OK: {len(rows)} rows (not shown: check the QC pictures first)")


# ── dice ─────────────────────────────────────────────────────────────────────
def segment(src, dst):
    if os.path.exists(f"{dst}/.done"):
        return True
    r = None
    for _ in range(3):
        shutil.rmtree(dst, ignore_errors=True)
        os.makedirs(dst)
        r = subprocess.run(["TotalSegmentator", "-i", src, "-o", dst, "-ta", "brain_structures", "-d", "gpu"],
                           capture_output=True, text=True)
        if r.returncode == 0 and glob.glob(f"{dst}/*.nii.gz"):
            open(f"{dst}/.done", "w").close()
            return True
        time.sleep(1 if args.smoke else 60)
    print(f"  ERROR TotalSegmentator failed 3 times on {src}\n{r.stderr[-800:]}", flush=True)
    return False


def compare(job):
    from svara import metrics
    method, case, rd, fd = job
    rows = []
    for f in sorted(glob.glob(f"{rd}/*.nii.gz")):
        img = nib.load(f)
        a = np.asarray(img.dataobj) > 0
        p = f"{fd}/{os.path.basename(f)}"
        b = np.asarray(nib.load(p).dataobj) > 0 if os.path.exists(p) else np.zeros_like(a)
        if a.any():
            rows.append({"case": case, "group": case.split("_")[0], "method": method, "structure": os.path.basename(f)[:-7],
                         "dice": metrics.dice(a, b), "hd95_mm": metrics.hd95(a, b, img.header.get_zooms()[:3]),
                         "real_voxels": int(a.sum()), "synthetic_voxels": int(b.sum())})
    return rows


def dice_stage():
    ids, jobs, bad = cases(), [], 0
    methods = ["pix2pix"] if args.smoke else MAIN + SPLITS + ["1x25"]
    for i, case in enumerate(ids, 1):
        src = f"{OUT}/real_ct/{case}.nii.gz"
        if not os.path.exists(src):
            img = nib.load(f"{DATA}/{case}/ct.nii.gz")
            ct = np.clip(img.get_fdata(dtype=np.float32), -1000, 2000)
            ct[nib.load(f"{DATA}/{case}/mask.nii.gz").get_fdata() <= 0.5] = -1000
            os.makedirs(os.path.dirname(src), exist_ok=True)
            nib.save(nib.Nifti1Image(np.rint(ct).astype(np.int16), img.affine), src)
        rd = f"{OUT}/seg/real/{case}"
        if not segment(src, rd):
            bad += 1
            continue
        for m in methods:
            if os.path.exists(vol(m, case)):
                fd = f"{OUT}/seg/{m}/{case}"
                if segment(vol(m, case), fd):
                    jobs.append((m, case, rd, fd))
                else:
                    bad += 1
        print(f"  segmented {i}/{len(ids)} {case}", flush=True)
    with ProcessPoolExecutor(C.WORKERS) as ex:
        rows = [r for rs in ex.map(compare, jobs) for r in rs]
    pd.DataFrame(rows).to_csv(f"{OUT}/dice_hd95.csv", index=False)
    print(f"DICE finished: {len(jobs)} volumes compared, {bad} failed")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    {"prepare": prepare, "run": run, "score": score, "dice": dice_stage}[args.stage]()
