"""
config.py - the ONLY file you should need to edit.

Every path can also be set from the shell, e.g.
    export SVARA_ROOT=/kaggle/working/SVARA
Run  python 00_check_setup.py  after any change: it tells you what is wrong.
"""
import os


def _env(name, default):
    return os.environ.get(name, default)


# ── paths ────────────────────────────────────────────────────────────────────
ROOT      = _env("SVARA_ROOT", "/media/rvcse22/CSERV/SVARA")
TASK1     = _env("SVARA_TASK1",     f"{ROOT}/Task1/brain")        # 180 training cases: mr, ct, mask
TASK1_VAL = _env("SVARA_TASK1_VAL", f"{ROOT}/Task1_val/brain")    # 30 validation cases: mr, mask
# 256x256 .npy slices made by preprocess.py (needed only for training)
PROCESSED = _env("SVARA_PROCESSED", f"{ROOT}/cycle_gan/cg/processed/brain/train")
# everything this package writes goes here; nothing in the old project is touched
OUT       = _env("SVARA_OUT", f"{ROOT}/journal_results")

# ── the three checkpoints behind the 21 Dec leaderboard results ──────────────
ORIGINAL = {
    "pix2pix":   _env("SVARA_CKPT_PIX2PIX",   f"{ROOT}/checkpoints/epoch_50.pth"),
    "cyclegan":  _env("SVARA_CKPT_CYCLEGAN",  f"{ROOT}/cycle_gan/cg/mrict/checkpoints/epoch_160.pth"),
    "diffusion": _env("SVARA_CKPT_DIFFUSION", f"{ROOT}/diffusion_model/checkpoints/latest.pth"),
}

# ── inference ────────────────────────────────────────────────────────────────
# DDIM steps: set this to the number used for the 21 Dec diffusion submission.
DDIM_STEPS = int(_env("SVARA_DDIM_STEPS", "100"))
BATCH      = int(_env("SVARA_BATCH", "16"))     # lower to 4 if the GPU runs out of memory
AMP        = _env("SVARA_AMP", "1") == "1"      # mixed precision, about 2x faster for diffusion
WORKERS    = int(_env("SVARA_WORKERS", "4"))    # CPU processes for metrics

MODELS = ["pix2pix", "cyclegan", "diffusion"]


def checkpoint(tag, model):
    """tag 'original' = existing checkpoints; any other tag = runs made by 09_train.py."""
    if tag == "original":
        return ORIGINAL[model]
    return f"{OUT}/training/{tag}/{model}/latest.pth"


def volume_dir(tag, split, method):
    return f"{OUT}/{tag}/volumes_{split}/{method}"
