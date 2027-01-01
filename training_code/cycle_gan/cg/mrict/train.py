import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
import os
import csv
import itertools
from pytorch_msssim import ssim as ssim_fn

from scripts.dataset import get_loader
from scripts.models import ResNetGenerator, PatchDiscriminator
from scripts.utils import save_sample_cyclegan, compute_metrics

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

LR_GEN       = 2e-4
LR_DISC      = 1e-4
BATCH_SIZE   = 4
NUM_EPOCHS   = 200

# CycleGAN loss weights
LAMBDA_CYCLE = 10.0   # cycle-consistency weight (both directions)
LAMBDA_ID    = 5.0    # identity loss weight (keeps colour/intensity stable)
LAMBDA_SSIM  = 5.0    # structural similarity loss on the forward MRI->CT path

WARMUP_EPOCHS = 5     # first N epochs: discriminators disabled

CHECKPOINT_DIR = "/media/rvcse22/CSERV/SVARA/cycle_gan/cg/mrict/checkpoints"
METRICS_FILE   = "metrics_log.csv"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

mse_loss = nn.MSELoss()   # LSGAN adversarial loss (more stable than BCE)
l1_loss  = nn.L1Loss()
# ─────────────────────────────────────────────────────────────────────────────


def init_metrics_file():
    if not os.path.exists(METRICS_FILE):
        with open(METRICS_FILE, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "epoch",
                "loss_D_CT",        # discriminator for CT domain
                "loss_D_MRI",       # discriminator for MRI domain
                "loss_G_adv",       # generator adversarial (both directions)
                "loss_cycle",       # cycle-consistency (forward + backward)
                "loss_identity",    # identity loss (both directions)
                "loss_ssim",        # SSIM loss on MRI->CT direction
                "val_SSIM",         # validation SSIM (MRI->CT vs real CT)
                "val_PSNR_dB"       # validation PSNR
            ])
        print(f"Created metrics log: {METRICS_FILE}")


def log_metrics(epoch, d_ct, d_mri, g_adv, cycle, identity, ssim_l, val_ssim, val_psnr):
    with open(METRICS_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            epoch,
            f"{d_ct:.5f}", f"{d_mri:.5f}",
            f"{g_adv:.5f}", f"{cycle:.5f}",
            f"{identity:.5f}", f"{ssim_l:.5f}",
            f"{val_ssim:.5f}", f"{val_psnr:.3f}",
        ])


def save_checkpoint(epoch, G_MRI2CT, G_CT2MRI, D_CT, D_MRI,
                    opt_gen, opt_disc):
    checkpoint = {
        "epoch":     epoch,
        "G_MRI2CT":  G_MRI2CT.state_dict(),
        "G_CT2MRI":  G_CT2MRI.state_dict(),
        "D_CT":      D_CT.state_dict(),
        "D_MRI":     D_MRI.state_dict(),
        "opt_gen":   opt_gen.state_dict(),
        "opt_disc":  opt_disc.state_dict(),
    }
    torch.save(checkpoint, f"{CHECKPOINT_DIR}/latest.pth")
    if epoch % 10 == 0:
        torch.save(checkpoint, f"{CHECKPOINT_DIR}/epoch_{epoch}.pth")
        print(f"  Saved backup checkpoint: epoch_{epoch}.pth")


def load_checkpoint(path, G_MRI2CT, G_CT2MRI, D_CT, D_MRI,
                    opt_gen, opt_disc):
    ckpt = torch.load(path, map_location=DEVICE, weights_only=True)
    G_MRI2CT.load_state_dict(ckpt["G_MRI2CT"])
    G_CT2MRI.load_state_dict(ckpt["G_CT2MRI"])
    D_CT.load_state_dict(ckpt["D_CT"])
    D_MRI.load_state_dict(ckpt["D_MRI"])
    opt_gen.load_state_dict(ckpt["opt_gen"])
    opt_disc.load_state_dict(ckpt["opt_disc"])
    print(f"Resumed from epoch {ckpt['epoch']}")
    return ckpt["epoch"]


# ─────────────────────────────────────────────────────────────────────────────
def main():
    # ── Two generators (one per direction), two discriminators ───────────────
    G_MRI2CT = ResNetGenerator().to(DEVICE)   # MRI  -> fake CT
    G_CT2MRI = ResNetGenerator().to(DEVICE)   # CT   -> fake MRI (for cycle)
    D_CT     = PatchDiscriminator().to(DEVICE) # judges real vs fake CT
    D_MRI    = PatchDiscriminator().to(DEVICE) # judges real vs fake MRI

    # Generators share one optimiser (standard CycleGAN practice)
    opt_gen  = optim.Adam(
        itertools.chain(G_MRI2CT.parameters(), G_CT2MRI.parameters()),
        lr=LR_GEN, betas=(0.5, 0.999)
    )
    # Discriminators share one optimiser
    opt_disc = optim.Adam(
        itertools.chain(D_CT.parameters(), D_MRI.parameters()),
        lr=LR_DISC, betas=(0.5, 0.999)
    )

    sched_gen  = CosineAnnealingLR(opt_gen,  T_max=NUM_EPOCHS, eta_min=1e-6)
    sched_disc = CosineAnnealingLR(opt_disc, T_max=NUM_EPOCHS, eta_min=1e-6)

    loader = get_loader(BATCH_SIZE)

    init_metrics_file()

    # ── Resume ────────────────────────────────────────────────────────────────
    start_epoch = 0
    if os.path.exists(f"{CHECKPOINT_DIR}/latest.pth"):
        start_epoch = load_checkpoint(
            f"{CHECKPOINT_DIR}/latest.pth",
            G_MRI2CT, G_CT2MRI, D_CT, D_MRI, opt_gen, opt_disc
        )

    print(f"Using device    : {DEVICE}")
    print(f"Dataset size    : {len(loader.dataset)} slices")
    print(f"Training from   : epoch {start_epoch + 1} to {NUM_EPOCHS}")
    print(f"Warmup epochs   : {WARMUP_EPOCHS} (discriminators disabled)")
    print(f"Lambda cycle    : {LAMBDA_CYCLE}")
    print(f"Lambda identity : {LAMBDA_ID}")
    print(f"Lambda SSIM     : {LAMBDA_SSIM}")
    print(f"Metrics log     : {METRICS_FILE}")

    for epoch in range(start_epoch, NUM_EPOCHS):
        G_MRI2CT.train(); G_CT2MRI.train()
        D_CT.train();     D_MRI.train()

        in_warmup = epoch < WARMUP_EPOCHS

        loop = tqdm(loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}", leave=False)
        running = {"D_CT": 0.0, "D_MRI": 0.0,
                   "G_adv": 0.0, "cycle": 0.0, "identity": 0.0, "ssim": 0.0}

        for batch_idx, (mri, ct) in enumerate(loop):
            mri, ct = mri.to(DEVICE), ct.to(DEVICE)

            # ── Forward passes ────────────────────────────────────────────────
            fake_ct  = G_MRI2CT(mri)   # MRI  -> synthetic CT
            fake_mri = G_CT2MRI(ct)    # CT   -> synthetic MRI

            # Cycle reconstructions
            rec_mri  = G_CT2MRI(fake_ct)   # synthetic CT -> reconstructed MRI
            rec_ct   = G_MRI2CT(fake_mri)  # synthetic MRI -> reconstructed CT

            # Identity outputs (generator applied to its own target domain)
            id_ct    = G_MRI2CT(ct)    # CT passed through G_MRI2CT -> should stay CT
            id_mri   = G_CT2MRI(mri)   # MRI passed through G_CT2MRI -> should stay MRI

            # ─────────────────────────────────────────────────────────────────
            # Train Discriminators (skip during warmup)
            # ─────────────────────────────────────────────────────────────────
            if not in_warmup and batch_idx % 2 == 0:
                # Discriminator CT
                real_target = torch.ones_like(D_CT(ct))
                fake_target = torch.zeros_like(D_CT(fake_ct.detach()))

                loss_D_CT = (
                    mse_loss(D_CT(ct),              real_target) +
                    mse_loss(D_CT(fake_ct.detach()), fake_target)
                ) / 2

                # Discriminator MRI
                real_target_mri = torch.ones_like(D_MRI(mri))
                fake_target_mri = torch.zeros_like(D_MRI(fake_mri.detach()))

                loss_D_MRI = (
                    mse_loss(D_MRI(mri),               real_target_mri) +
                    mse_loss(D_MRI(fake_mri.detach()),  fake_target_mri)
                ) / 2

                loss_D = loss_D_CT + loss_D_MRI

                opt_disc.zero_grad(set_to_none=True)
                loss_D.backward()
                opt_disc.step()

                running["D_CT"]  += loss_D_CT.item()
                running["D_MRI"] += loss_D_MRI.item()

            # ─────────────────────────────────────────────────────────────────
            # Train Generators
            # ─────────────────────────────────────────────────────────────────

            # Adversarial loss (fool discriminators)
            if not in_warmup:
                loss_G_adv = (
                    mse_loss(D_CT(fake_ct),   torch.ones_like(D_CT(fake_ct))) +
                    mse_loss(D_MRI(fake_mri), torch.ones_like(D_MRI(fake_mri)))
                )
            else:
                loss_G_adv = torch.tensor(0.0, device=DEVICE)

            # Cycle-consistency loss
            # Forward cycle : MRI -> fake_CT -> rec_MRI ≈ MRI
            # Backward cycle: CT  -> fake_MRI -> rec_CT  ≈ CT
            loss_cycle = (
                l1_loss(rec_mri, mri) +
                l1_loss(rec_ct,  ct)
            ) * LAMBDA_CYCLE

            # Identity loss — prevents unnecessary changes when the image is
            # already in the target domain (keeps CT values stable)
            loss_identity = (
                l1_loss(id_ct,  ct) +
                l1_loss(id_mri, mri)
            ) * LAMBDA_ID

            # SSIM loss on the primary MRI->CT direction
            loss_ssim = (1 - ssim_fn(
                (fake_ct + 1) / 2,
                (ct      + 1) / 2,
                data_range=1.0, size_average=True
            )) * LAMBDA_SSIM

            loss_G = loss_G_adv + loss_cycle + loss_identity + loss_ssim

            opt_gen.zero_grad(set_to_none=True)
            loss_G.backward()
            opt_gen.step()

            running["G_adv"]    += loss_G_adv.item()
            running["cycle"]    += loss_cycle.item()
            running["identity"] += loss_identity.item()
            running["ssim"]     += loss_ssim.item()

            loop.set_postfix(
                warmup=in_warmup,
                G_adv=f"{loss_G_adv.item():.3f}",
                cycle=f"{loss_cycle.item():.3f}",
                id=f"{loss_identity.item():.3f}",
            )

        sched_gen.step()
        sched_disc.step()

        n = len(loader)
        avg_D_CT     = running["D_CT"]     / n
        avg_D_MRI    = running["D_MRI"]    / n
        avg_G_adv    = running["G_adv"]    / n
        avg_cycle    = running["cycle"]    / n
        avg_identity = running["identity"] / n
        avg_ssim     = running["ssim"]     / n

        val_ssim, val_psnr = compute_metrics(G_MRI2CT, loader, DEVICE)

        status = "[WARMUP] " if in_warmup else ""
        print(
            f"{status}Epoch {epoch+1:>3}/{NUM_EPOCHS} | "
            f"D_CT={avg_D_CT:.3f}  D_MRI={avg_D_MRI:.3f}  "
            f"G_adv={avg_G_adv:.3f}  cycle={avg_cycle:.3f}  "
            f"id={avg_identity:.3f}  ssim_loss={avg_ssim:.4f} | "
            f"Val SSIM={val_ssim:.4f}  PSNR={val_psnr:.2f}dB"
        )

        log_metrics(epoch + 1, avg_D_CT, avg_D_MRI, avg_G_adv,
                    avg_cycle, avg_identity, avg_ssim, val_ssim, val_psnr)
        save_checkpoint(epoch + 1, G_MRI2CT, G_CT2MRI, D_CT, D_MRI,
                        opt_gen, opt_disc)
        save_sample_cyclegan(epoch + 1, G_MRI2CT, G_CT2MRI, loader, DEVICE)

    print("Training complete!")
    print(f"All metrics saved to: {METRICS_FILE}")


if __name__ == "__main__":
    main()
