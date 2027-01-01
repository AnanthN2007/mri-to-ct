import torch
import torch.nn as nn


# ─────────────────────────────────────────────────────────────────────────────
# Shared building blocks
# ─────────────────────────────────────────────────────────────────────────────

class ResidualBlock(nn.Module):
    """
    ResNet residual block used inside the CycleGAN Generator.

    Structure: Conv -> InstanceNorm -> ReLU -> Conv -> InstanceNorm
    The input is added to the output (skip connection), so gradients
    flow cleanly through very deep generators.

    WHY InstanceNorm instead of BatchNorm:
    BatchNorm normalises across the batch dimension — it conflates
    statistics from different images, which hurts style/appearance
    consistency. InstanceNorm normalises each image independently,
    preserving per-image contrast, which matters for medical images
    where tissue intensity varies across patients.
    """
    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, 3, bias=False),
            nn.InstanceNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, 3, bias=False),
            nn.InstanceNorm2d(channels),
        )

    def forward(self, x):
        return x + self.block(x)


# ─────────────────────────────────────────────────────────────────────────────
# CycleGAN Generator — ResNet-9 blocks
# ─────────────────────────────────────────────────────────────────────────────

class ResNetGenerator(nn.Module):
    """
    CycleGAN Generator based on the ResNet architecture (Johnson et al.).

    WHY ResNet instead of U-Net used in Pix2Pix:
    - U-Net skip connections assume paired inputs/outputs share low-level
      spatial features — valid when you have pixel-aligned pairs (Pix2Pix).
    - CycleGAN is unpaired: MRI and CT from DIFFERENT patients. Skip
      connections would leak MRI-specific texture directly into the CT
      output, preventing the generator from learning the true domain mapping.
    - ResNet generators have no such leakage; they learn a global mapping
      through residual blocks in a compressed feature space.

    Architecture (for 256x256 inputs):
      Encoder  : 3 conv layers (downsample to 64x64 feature maps)
      Transform: 9 residual blocks (domain mapping in feature space)
      Decoder  : 3 conv layers (upsample back to 256x256)
      Output   : Tanh -> values in [-1, 1]

    Input:  (B, 1, 256, 256)  — single-channel image (MRI or CT)
    Output: (B, 1, 256, 256)  — translated image (synthetic CT or cycle-MRI)
    """
    def __init__(self, in_channels=1, out_channels=1, ngf=64, n_residual=9):
        super().__init__()

        # ── Encoder ──────────────────────────────────────────────────────────
        encoder = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(in_channels, ngf, 7, bias=False),
            nn.InstanceNorm2d(ngf),
            nn.ReLU(inplace=True),

            nn.Conv2d(ngf,     ngf * 2, 3, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(ngf * 2),
            nn.ReLU(inplace=True),

            nn.Conv2d(ngf * 2, ngf * 4, 3, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(ngf * 4),
            nn.ReLU(inplace=True),
        ]

        # ── Residual Transform ────────────────────────────────────────────────
        residual = [ResidualBlock(ngf * 4) for _ in range(n_residual)]

        # ── Decoder ───────────────────────────────────────────────────────────
        decoder = [
            nn.ConvTranspose2d(ngf * 4, ngf * 2, 3, stride=2,
                               padding=1, output_padding=1, bias=False),
            nn.InstanceNorm2d(ngf * 2),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(ngf * 2, ngf, 3, stride=2,
                               padding=1, output_padding=1, bias=False),
            nn.InstanceNorm2d(ngf),
            nn.ReLU(inplace=True),

            nn.ReflectionPad2d(3),
            nn.Conv2d(ngf, out_channels, 7),
            nn.Tanh(),
        ]

        self.model = nn.Sequential(*encoder, *residual, *decoder)

    def forward(self, x):
        return self.model(x)


# ─────────────────────────────────────────────────────────────────────────────
# CycleGAN Discriminator — 70x70 PatchGAN (unpaired, single-channel input)
# ─────────────────────────────────────────────────────────────────────────────

class PatchDiscriminator(nn.Module):
    """
    70x70 PatchGAN Discriminator for CycleGAN.

    KEY DIFFERENCE from Pix2Pix discriminator:
    - Pix2Pix discriminator receives a PAIRED (MRI, CT) concatenation
      as input (2 channels) because it judges whether a pair is real.
    - CycleGAN discriminator receives a SINGLE image (1 channel) because
      it independently judges whether an image looks like a real CT (or
      real MRI), with no reference to the paired input.

    WHY InstanceNorm (not BatchNorm):
    Normalises per-image, preserving patient-specific intensity
    distributions — critical for medical image discrimination.

    Input:  (B, 1, 256, 256)  — single image (real CT or fake CT)
    Output: (B, 1,  30,  30)  — patch-level real/fake score map
    """
    def __init__(self, in_channels=1, ndf=64):
        super().__init__()

        self.model = nn.Sequential(
            # No InstanceNorm on first layer (standard practice)
            nn.Conv2d(in_channels, ndf, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(ndf,     ndf * 2, 4, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(ndf * 2, ndf * 4, 4, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),

            # stride=1 to maintain spatial resolution for patch output
            nn.Conv2d(ndf * 4, ndf * 8, 4, stride=1, padding=1, bias=False),
            nn.InstanceNorm2d(ndf * 8),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(ndf * 8, 1, 4, stride=1, padding=1),
        )

    def forward(self, x):
        return self.model(x)


# ─────────────────────────────────────────────────────────────────────────────
# Convenience aliases used by train.py / evaluate.py
# ─────────────────────────────────────────────────────────────────────────────
# G_MRI2CT : MRI  -> synthetic CT
# G_CT2MRI : CT   -> reconstructed MRI  (cycle consistency)
# D_CT     : judges whether a CT image is real or fake
# D_MRI    : judges whether an MRI image is real or fake

Generator     = ResNetGenerator
Discriminator = PatchDiscriminator
