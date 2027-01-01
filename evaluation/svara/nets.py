"""
nets.py - the project's own networks, copied unchanged from
  pix2pix   scripts/models.py   (Generator, Discriminator)
  cyclegan  scripts/models.py   (ResNetGenerator, PatchDiscriminator)
  diffusion scripts/unet.py     (ConditionalUNet)
They are bundled so this package never imports the wrong 'scripts' folder.
Checkpoints are loaded with strict=True, so any mismatch raises an error.
"""
import math

import torch
import torch.nn as nn


# ===== Pix2Pix =====
# ─────────────────────────────────────────────────────────────────────────────
# Generator — U-Net
# ─────────────────────────────────────────────────────────────────────────────

class DownBlock(nn.Module):
    def __init__(self, in_c, out_c, use_bn=True):
        super().__init__()
        layers = [nn.Conv2d(in_c, out_c, 4, stride=2, padding=1, bias=False)]
        if use_bn:
            layers.append(nn.BatchNorm2d(out_c))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class UpBlock(nn.Module):
    def __init__(self, in_c, out_c, use_dropout=False):
        super().__init__()
        layers = [
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(in_c, out_c, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
        ]
        if use_dropout:
            layers.append(nn.Dropout(0.5))
        layers.append(nn.ReLU(inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class Pix2PixGenerator(nn.Module):
    def __init__(self):
        super().__init__()

        # Encoder
        self.d1 = DownBlock(1,   64,  use_bn=False)  # (B,  64, 128, 128)
        self.d2 = DownBlock(64,  128)                 # (B, 128,  64,  64)
        self.d3 = DownBlock(128, 256)                 # (B, 256,  32,  32)
        self.d4 = DownBlock(256, 512)                 # (B, 512,  16,  16)
        self.d5 = DownBlock(512, 512)                 # (B, 512,   8,   8)
        self.d6 = DownBlock(512, 512)                 # (B, 512,   4,   4)
        self.d7 = DownBlock(512, 512)                 # (B, 512,   2,   2)

        # Bottleneck — no BN, acts as compressed latent representation
        self.bottleneck = nn.Sequential(
            nn.Conv2d(512, 512, 4, stride=2, padding=1, bias=False),  # (B, 512, 1, 1)
            nn.ReLU(inplace=True)
        )

        # Decoder — in_c is doubled at each level due to skip connection concat
        self.u1 = UpBlock(512,    512, use_dropout=True)   # (B, 512,   2,   2)
        self.u2 = UpBlock(512*2,  512, use_dropout=True)   # (B, 512,   4,   4)
        self.u3 = UpBlock(512*2,  512, use_dropout=True)   # (B, 512,   8,   8)
        self.u4 = UpBlock(512*2,  512)                      # (B, 512,  16,  16)
        self.u5 = UpBlock(512*2,  256)                      # (B, 256,  32,  32)
        self.u6 = UpBlock(256*2,  128)                      # (B, 128,  64,  64)
        self.u7 = UpBlock(128*2,  64)                       # (B,  64, 128, 128)

        # Final output layer — bilinear upsample here too
        self.final = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(64*2, 1, 3, stride=1, padding=1),    # (B,   1, 256, 256)
            nn.Tanh()
        )

    def forward(self, x):
        # Encoder path
        d1 = self.d1(x)
        d2 = self.d2(d1)
        d3 = self.d3(d2)
        d4 = self.d4(d3)
        d5 = self.d5(d4)
        d6 = self.d6(d5)
        d7 = self.d7(d6)
        bn = self.bottleneck(d7)

        # Decoder path with skip connections
        u1 = self.u1(bn)
        u2 = self.u2(torch.cat([u1, d7], dim=1))
        u3 = self.u3(torch.cat([u2, d6], dim=1))
        u4 = self.u4(torch.cat([u3, d5], dim=1))
        u5 = self.u5(torch.cat([u4, d4], dim=1))
        u6 = self.u6(torch.cat([u5, d3], dim=1))
        u7 = self.u7(torch.cat([u6, d2], dim=1))

        return self.final(torch.cat([u7, d1], dim=1))


# ─────────────────────────────────────────────────────────────────────────────
# Discriminator — 70x70 PatchGAN
# ─────────────────────────────────────────────────────────────────────────────

class Pix2PixDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()

        self.model = nn.Sequential(
            # No BN on first layer per original paper
            nn.Conv2d(2, 64, 4, stride=2, padding=1),               # (B,  64, 128, 128)
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(64,  128, 4, stride=2, padding=1, bias=False), # (B, 128,  64,  64)
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(128, 256, 4, stride=2, padding=1, bias=False), # (B, 256,  32,  32)
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),

            # stride=1 from here — maintains spatial resolution for patch output
            nn.Conv2d(256, 512, 4, stride=1, padding=1, bias=False), # (B, 512,  31,  31)
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(512, 1,   4, stride=1, padding=1),             # (B,   1,  30,  30)
        )

    def forward(self, x):
        return self.model(x)


# ===== CycleGAN =====
# ─────────────────────────────────────────────────────────────────────────────
# Shared building blocks
# ─────────────────────────────────────────────────────────────────────────────

class CGResidualBlock(nn.Module):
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
        residual = [CGResidualBlock(ngf * 4) for _ in range(n_residual)]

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


# ===== Diffusion =====
def get_groups(c):
    for g in [32, 16, 8, 4, 2, 1]:
        if c % g == 0:
            return g
    return 1


def timestep_embedding(t, dim):
    half  = dim // 2
    freqs = torch.exp(
        -math.log(10000) * torch.arange(half, device=t.device) / half
    )
    args = t[:, None].float() * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class TimeEmbed(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.net = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.SiLU(),
            nn.Linear(dim * 4, dim * 4),
            nn.SiLU(),
        )

    def forward(self, t):
        return self.net(timestep_embedding(t, self.dim))


class ResBlock(nn.Module):
    def __init__(self, in_c, out_c, time_dim):
        super().__init__()
        self.norm1     = nn.GroupNorm(get_groups(in_c), in_c)
        self.conv1     = nn.Conv2d(in_c, out_c, 3, padding=1)
        self.norm2     = nn.GroupNorm(get_groups(out_c), out_c)
        self.conv2     = nn.Conv2d(out_c, out_c, 3, padding=1)
        self.time_proj = nn.Linear(time_dim, out_c)
        self.skip      = nn.Conv2d(in_c, out_c, 1) if in_c != out_c else nn.Identity()
        self.act       = nn.SiLU()

    def forward(self, x, t_emb):
        h = self.conv1(self.act(self.norm1(x)))
        h = h + self.time_proj(self.act(t_emb))[:, :, None, None]
        h = self.conv2(self.act(self.norm2(h)))
        return h + self.skip(x)


class AttentionBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        heads      = min(8, max(1, dim // 32))
        self.norm  = nn.GroupNorm(get_groups(dim), dim)
        self.qkv   = nn.Conv2d(dim, dim * 3, 1)
        self.proj  = nn.Conv2d(dim, dim, 1)
        self.heads = heads
        self.scale = (dim // heads) ** -0.5

    def forward(self, x):
        B, C, H, W = x.shape
        h          = self.norm(x)
        qkv        = self.qkv(h).reshape(B, 3, self.heads, C // self.heads, H * W)
        q, k, v    = qkv.unbind(1)
        attn       = torch.einsum('bhcn,bhcm->bhnm', q, k) * self.scale
        attn       = attn.softmax(dim=-1)
        out        = torch.einsum('bhnm,bhcm->bhcn', attn, v)
        out        = out.reshape(B, C, H, W)
        return x + self.proj(out)


class ConditionalUNet(nn.Module):
    def __init__(self, base_dim=64, time_dim=256):
        super().__init__()
        d  = base_dim
        td = time_dim * 4

        self.time_embed = TimeEmbed(time_dim)
        self.init_conv  = nn.Conv2d(2, d, 3, padding=1)

        # Encoder
        self.res1  = ResBlock(d,    d*2,  td)
        self.down1 = nn.Conv2d(d*2, d*2,  3, stride=2, padding=1)  # 128

        self.res2  = ResBlock(d*2,  d*4,  td)
        self.down2 = nn.Conv2d(d*4, d*4,  3, stride=2, padding=1)  # 64

        self.res3  = ResBlock(d*4,  d*8,  td)
        self.down3 = nn.Conv2d(d*8, d*8,  3, stride=2, padding=1)  # 32

        self.res4  = ResBlock(d*8,  d*8,  td)
        self.attn4 = AttentionBlock(d*8)                            # attn@32
        self.down4 = nn.Conv2d(d*8, d*8,  3, stride=2, padding=1)  # 16

        # Bottleneck
        self.mid1  = ResBlock(d*8,  d*8,  td)
        self.mida  = AttentionBlock(d*8)                            # attn@16
        self.mid2  = ResBlock(d*8,  d*8,  td)

        # Decoder
        self.up4    = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.ures4  = ResBlock(d*8 + d*8, d*8, td)
        self.uattn4 = AttentionBlock(d*8)                           # attn@32

        self.up3    = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.ures3  = ResBlock(d*8 + d*8, d*4, td)

        self.up2    = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.ures2  = ResBlock(d*4 + d*4, d*2, td)

        self.up1    = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.ures1  = ResBlock(d*2 + d*2, d,   td)

        self.final  = nn.Sequential(
            nn.GroupNorm(get_groups(d), d),
            nn.SiLU(),
            nn.Conv2d(d, 1, 1)
        )

    def forward(self, x_noisy, t, cond):
        x   = torch.cat([cond, x_noisy], dim=1)
        t_e = self.time_embed(t)
        x   = self.init_conv(x)

        s1  = self.res1(x,  t_e);              x = self.down1(s1)
        s2  = self.res2(x,  t_e);              x = self.down2(s2)
        s3  = self.res3(x,  t_e);              x = self.down3(s3)
        s4  = self.attn4(self.res4(x, t_e));   x = self.down4(s4)

        x   = self.mid2(self.mida(self.mid1(x, t_e)), t_e)

        x   = self.up4(x);  x = self.uattn4(self.ures4(torch.cat([x, s4], dim=1), t_e))
        x   = self.up3(x);  x = self.ures3(torch.cat([x, s3], dim=1), t_e)
        x   = self.up2(x);  x = self.ures2(torch.cat([x, s2], dim=1), t_e)
        x   = self.up1(x);  x = self.ures1(torch.cat([x, s1], dim=1), t_e)

        return self.final(x)
