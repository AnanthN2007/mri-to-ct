"""
12_epoch_curve.py - had each model levelled off when its training stopped? No retraining.
Scores the saved checkpoints on 30 external patients (unseen) and 12 training patients.
Waits for run_external.sh to finish, so it can be started now and left alone.
Finished rows are skipped. Scores go to the CSV only and are never printed.
  python 12_epoch_curve.py
"""
import glob, os, re, subprocess, time
import numpy as np
import pandas as pd
import config as C

while subprocess.run(["pgrep", "-f", "^bash .*run_external.sh"], capture_output=True).returncode == 0:
    time.sleep(60)

import torch  # noqa: E402
from svara import core, metrics  # noqa: E402
gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
if "A100" not in gpu:
    raise SystemExit(f"Not on an A100 (found {gpu}).")

FOLDERS = {"pix2pix": f"{C.ROOT}/checkpoints", "cyclegan": f"{C.ROOT}/cycle_gan/cg/mrict/checkpoints",
           "diffusion": f"{C.ROOT}/diffusion_model/checkpoints"}
groups = {}
for p in sorted(glob.glob(f"{C.ROOT}/external/prepared/*/mask.nii.gz")):
    c = os.path.basename(os.path.dirname(p))
    groups.setdefault(c.split("_")[0], []).append((c, os.path.dirname(p), "external"))
patients = [x for g in sorted(groups) for x in groups[g][:10]]
patients += [(c, core.case_dir(c, "test36"), "training") for c in core.per_centre(core.cases_for("test36"), 4)]
print(f"{len(patients)} patients on {gpu}", flush=True)

out = f"{C.OUT}/epoch_curve.csv"
rows = pd.read_csv(out).to_dict("records") if os.path.exists(out) else []
done = {(r["model"], r["epoch"], r["case"]) for r in rows}
for model, folder in FOLDERS.items():
    files = {int(re.search(r"(\d+)", os.path.basename(p)).group(1)): p for p in glob.glob(f"{folder}/epoch_*.pth")}
    epochs = [e for e in sorted(files) if model != "diffusion" or e % 25 == 0]
    for e in epochs:
        todo = [p for p in patients if (model, e, p[0]) not in done]
        if not todo:
            continue
        try:
            net, stored = core.load_net(model, files[e])
        except (Exception, SystemExit) as err:
            print(f"SKIPPED {model} epoch {e}: {str(err)[:200]}", flush=True)
            continue
        t = time.time()
        for case, path, kind in todo:
            try:
                d = core.load_case(path, with_ct=True)
                kw = {"steps": 10} if model == "diffusion" else {}
                v = core.synthesize(model, net, d, case, **kw)
                if not np.isfinite(v).all():
                    v = core.synthesize(model, net, d, case, amp=False, **kw)
                m, ct = d["mask"], d["ct"]
                bone = m & (ct > metrics.BONE)
                rows.append({"model": model, "epoch": e, "stored_epoch": stored, "case": case, "set": kind,
                             "mae_hu": metrics.mae(ct, v, m), "psnr_db": metrics.psnr(ct, v, m), "mae_bone_hu": metrics.mae(ct, v, bone)})
            except Exception as err:
                print(f"ERROR {model} {e} {case}: {type(err).__name__}: {err}", flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"{model} epoch {e} (stored {stored}): {len(todo)} patients, {time.time() - t:.0f} s", flush=True)
        del net
        torch.cuda.empty_cache()
print("=== EPOCH CURVE DONE", flush=True)
