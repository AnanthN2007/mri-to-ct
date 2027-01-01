"""
14_path_length.py - CPU only. How far off would a treatment beam's range be on each synthetic CT?
Water-equivalent path length (WEPL) on synthetic CT minus WEPL on real CT, 60 external patients.
This is not a dose calculation.

PLAN, FIXED BEFORE ANY RESULT WAS SEEN
  Beams     180 directions in the axial plane, every 2 degrees (as in Koike 2020, PMC6976735).
  Target    virtual ball, 20 mm radius (these patients have no treatment target). 'centre': middle of the head,
            75 mm below its top. 'low': 105 mm below the top. Parallel rays 4 mm apart cover the ball.
  Path      skin to the far side of the ball (as in Tang 2027, PMC13889942). Difference = synthetic - real.
  HU table  matRad's default table (relative stopping power / electron density), the same for every CT.
  Contour   'own': real CT inside its own body outline, synthetic CT inside the MR head outline + 2 mm, so invented
            headrests are left out, as a planner would do. 'same': both inside the real CT outline.
  MAIN      mean absolute difference per patient, target 'centre', contour 'own':
            4x25 vs cyclegan, 4x25 vs pix2pix, 4x25 vs 1x100. Paired Wilcoxon, Holm for 3 tests. All 60 patients.
  SECONDARY signed difference, 95th percentile, share of beams with mean absolute difference > 3 mm,
            'low' target, 'same' contour, and the 55 patients left without the 5 flagged at QC.

  python 14_path_length.py
Output: journal_results/external/path_length.csv.gz, packed in ~/svara_path_length.zip
"""
import importlib
import os
import zipfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

E = importlib.import_module("13_where_is_the_error")
X, C = E.X, E.C
HU = [-1024, -999, -90, -45, 0, 100, 350, 3000]
RSP = [0.001, 0.001, 0.95, 0.99, 1, 1.095, 1.199, 2.505]
RADIUS, GAP, LENGTH = 20.0, 4.0, 170.0
ANGLES = np.arange(0, 360, 2)


def rays(centre):
    """Sample points (1 mm apart) for every beam and ray, and which of them count. Voxels are 1 mm."""
    g = np.arange(-RADIUS, RADIUS + 0.1, GAP)
    u, w = (a.ravel() for a in np.meshgrid(g, g))
    k = u ** 2 + w ** 2 <= RADIUS ** 2
    u, w = u[k], w[k]
    far = np.sqrt(RADIUS ** 2 - u ** 2 - w ** 2)            # far side of the ball along the ray
    t = np.arange(-LENGTH, RADIUS) + 0.5
    a = np.deg2rad(ANGLES)[:, None, None]
    dx, dy = np.sin(a), -np.cos(a)                           # travel direction
    x = centre[0] + t * dx + u[None, :, None] * -dy
    y = centre[1] + t * dy + u[None, :, None] * dx
    z = np.broadcast_to(centre[2] + w[None, :, None], x.shape)
    weight = np.clip(far[:, None] - t + 0.5, 0, 1)           # part of the last step inside the ball
    return np.stack([x, y, z]).astype(np.float32), weight.astype(np.float32)


def wepl(hu, contour, pts, weight):
    r = np.interp(hu, HU, RSP).astype(np.float32) * contour
    return (ndi.map_coordinates(r, pts, order=1, mode="constant", cval=0.0) * weight).sum(-1)   # beams x rays, mm


def one(case):
    ct, _, mask, body, head = E.load(case)
    zoom = np.abs(np.linalg.eigvals(X.nib.load(f"{X.DATA}/{case}/ct.nii.gz").affine[:3, :3]))
    if not np.allclose(zoom, 1, atol=0.02):
        raise ValueError(f"{case}: voxels are not 1 mm")
    lo, hi = X.bbox(body)
    vols = {m: E.ras(X.vol(m, case)) for m in E.METHODS}
    out = []
    for target, below in (("centre", 75), ("low", 105)):
        z = hi[2] - below
        q = np.argwhere(body[:, :, hi[2] - 75])              # same middle point for both targets
        p, wt = rays([*((q.min(0) + q.max(0)) / 2), z])
        for contour, cr, cs in (("own", body, head), ("same", body, body)):
            real = wepl(ct, cr, p, wt)
            for m, v in vols.items():
                d = wepl(v, cs, p, wt) - real
                a = np.abs(d)
                out.append(pd.DataFrame({"case": case, "method": m, "target": target, "contour": contour, "angle": ANGLES,
                                         "real_mm": real.mean(1), "signed_mm": d.mean(1), "abs_mm": a.mean(1),
                                         "p95_mm": np.percentile(a, 95, axis=1)}))
    return pd.concat(out)


if __name__ == "__main__":
    ids, parts = X.cases(), []
    with ProcessPoolExecutor(min(C.WORKERS, 8)) as ex:
        for i, r in enumerate(ex.map(one, ids), 1):
            parts.append(r)
            print(f"  {i}/{len(ids)}", flush=True)
    d = pd.concat(parts)
    p = f"{X.OUT}/path_length.csv.gz"
    d.round(3).to_csv(p, index=False)
    z = os.path.expanduser("~/svara_path_length.zip")
    with zipfile.ZipFile(z, "w") as f:
        f.write(p, "path_length.csv.gz")
        f.write(os.path.abspath(__file__), "14_path_length.py")
    print(d.groupby(["target", "contour", "method"], sort=False)[["real_mm", "signed_mm", "abs_mm", "p95_mm"]].mean().round(2).to_string())
    print("READY:", z)
