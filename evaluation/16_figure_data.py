"""
16_figure_data.py - CPU only, a few minutes. Collects what the paper's image figures need. No model is run.
Saves axial and coronal slices only (no side views, so no face profile) for a few patients:
  external: typical (error inside the head closest to the median), lowest and highest error, and the four shown before
  SynthRAD: one training patient per hospital
Also copies the final tables and records which checkpoint files were used.
  python 16_figure_data.py
Output: ~/svara_figure_data.zip
"""
import datetime
import glob
import importlib
import io
import json
import os
import zipfile

import numpy as np

R = importlib.import_module("15_reviewer_checks")
X, C, ras = R.X, R.C, R.ras
EXTERNAL = ["MEN_sub-03", "CVD_sub-06", "MEN_sub-17", "VS_sub-04", "VS_sub-13", "MEN_sub-12", "CVD_sub-12", "VS_sub-08"]
SYNTHRAD = ["1BA012", "1BB002", "1BC004"]

if __name__ == "__main__":
    z, missing = os.path.expanduser("~/svara_figure_data.zip"), []
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
        for job in [("external", c) for c in EXTERNAL] + [("training", c) for c in SYNTHRAD]:
            folder, vols = R.paths(job)
            if job[0] == "external":
                vols.update({m: X.vol(m, job[1]) for m in ("1x25", "10x10", "sd_4x25", "sd_10x10")})
            files = {**{k: f"{folder}/{k}.nii.gz" for k in ("ct", "mr", "mask")}, **vols}
            missing += [p for p in files.values() if not os.path.exists(p)]
            files = {k: p for k, p in files.items() if os.path.exists(p)}
            if "mask" not in files:
                continue
            m = ras(files["mask"]) > 0.5
            lo, hi = X.bbox(m)
            zs = [z0 for z0 in (hi[2] - 45, hi[2] - 60, hi[2] - 75, hi[2] - 90, hi[2] - 105, hi[2] - 120) if z0 >= 0]
            ys = [int(lo[1] + q * (hi[1] - lo[1])) for q in (0.4, 0.5, 0.6)]
            keep = {"axial_z": np.array(zs), "coronal_y": np.array(ys)}
            for k, p in files.items():
                v = ras(p).astype(np.float32)
                keep[f"{k}_axial"], keep[f"{k}_coronal"] = v[:, :, zs], v[:, ys, :]
            b = io.BytesIO()
            np.savez_compressed(b, **keep)
            f.writestr(f"slices/{job[0]}_{job[1]}.npz", b.getvalue())
            print("  saved", *job, flush=True)
        for p in sorted(glob.glob(f"{C.OUT}/original/*.csv") + glob.glob(f"{C.OUT}/step_budget/*.csv") + glob.glob(f"{C.OUT}/external/*.csv")
                        + glob.glob(f"{C.OUT}/*.csv") + glob.glob(f"{X.EXT}/mask_check.json")):
            f.write(p, "tables/" + os.path.relpath(p, C.ROOT).replace("/", "_"))
        info = {}
        for m, p in C.ORIGINAL.items():
            q = {"path": p, "exists": os.path.exists(p)}
            if q["exists"]:
                q["bytes"], q["modified"] = os.path.getsize(p), str(datetime.datetime.fromtimestamp(os.path.getmtime(p)))
                q["same_folder"] = {os.path.basename(s): str(datetime.datetime.fromtimestamp(os.path.getmtime(s)))
                                    for s in sorted(glob.glob(os.path.dirname(p) + "/*.pth"))}
            info[m] = q
        f.writestr("checkpoint_files.json", json.dumps(info, indent=1))
    print("missing files:", missing or "none")
    print(f"READY: {z}  ({os.path.getsize(z) / 1e6:.0f} MB)")
