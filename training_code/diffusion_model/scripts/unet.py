import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
import math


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
    """
    Conditional DDPM U-Net for MRI -> CT synthesis.
    Input:  noisy CT (1ch) + MRI condition (1ch) = 2ch
    Output: predicted noise (1ch)
    Attention only at 32x32 and 16x16 to save VRAM.
    """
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
