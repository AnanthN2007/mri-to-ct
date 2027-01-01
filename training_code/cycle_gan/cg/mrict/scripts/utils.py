import torch
import os
from torchvision.utils import save_image
from pytorch_msssim import ssim as ssim_fn


def save_sample_cyclegan(epoch, G_MRI2CT, G_CT2MRI, loader, device,
                         output_dir="outputs"):
    """
    Save a side-by-side grid for visual inspection each epoch.

    Columns per sample:
      [ MRI input | Fake CT (MRI->CT) | Real CT | Fake MRI (CT->MRI) | Real MRI ]

    This lets you verify both translation directions at a glance.
    """
    os.makedirs(output_dir, exist_ok=True)
    G_MRI2CT.eval()
    G_CT2MRI.eval()

    mri, ct = next(iter(loader))
    mri, ct = mri.to(device), ct.to(device)

    with torch.no_grad():
        fake_ct  = G_MRI2CT(mri)
        fake_mri = G_CT2MRI(ct)

    def to_01(x):
        return (x + 1) / 2

    # Stack: [MRI | fake_CT | real_CT | fake_MRI | real_MRI]
    grid = torch.cat([
        to_01(mri),
        to_01(fake_ct),
        to_01(ct),
        to_01(fake_mri),
        to_01(mri),   # real MRI again for easy comparison
    ], dim=0)

    save_image(grid, f"{output_dir}/epoch_{epoch}.png", nrow=mri.size(0))

    G_MRI2CT.train()
    G_CT2MRI.train()


# Keep old name as alias so evaluate.py can still import save_sample if needed
def save_sample(epoch, gen, loader, device, output_dir="outputs"):
    """Legacy alias — wraps save_sample_cyclegan for single-generator calls."""
    os.makedirs(output_dir, exist_ok=True)
    gen.eval()

    mri, ct = next(iter(loader))
    mri, ct = mri.to(device), ct.to(device)

    with torch.no_grad():
        fake_ct = gen(mri)

    def to_01(x):
        return (x + 1) / 2

    grid = torch.cat([to_01(mri), to_01(fake_ct), to_01(ct)], dim=0)
    save_image(grid, f"{output_dir}/epoch_{epoch}.png", nrow=mri.size(0))
    gen.train()


@torch.no_grad()
def compute_metrics(gen, loader, device, num_batches=5):
    """
    Compute average SSIM and PSNR over a few validation batches.

    Metrics computed on the primary MRI -> CT direction only.

    SSIM (Structural Similarity Index):
      Range: 0 to 1. Higher is better.
      Target for brain MRI->CT: > 0.85

    PSNR (Peak Signal-to-Noise Ratio):
      Unit: dB. Higher is better.
      Target for brain MRI->CT: > 28 dB

    MAE (Mean Absolute Error):
      Lower is better. Reported during evaluate.py --mode metrics.

    These are the three standard metrics reported in SynthRAD2023
    and most medical image synthesis papers.
    """
    gen.eval()

    ssim_total = 0.0
    psnr_total = 0.0
    count      = 0

    for i, (mri, ct) in enumerate(loader):
        if i >= num_batches:
            break

        mri, ct = mri.to(device), ct.to(device)
        fake_ct = gen(mri)

        fake_01 = (fake_ct + 1) / 2
        real_01 = (ct      + 1) / 2

        # SSIM
        s = ssim_fn(fake_01, real_01, data_range=1.0, size_average=True)
        ssim_total += s.item()

        # PSNR
        mse = torch.mean((fake_01 - real_01) ** 2)
        if mse.item() > 1e-10:
            psnr = 10 * torch.log10(torch.tensor(1.0) / mse)
            psnr_total += psnr.item()

        count += 1

    gen.train()

    if count == 0:
        return 0.0, 0.0

    return ssim_total / count, psnr_total / count
