"""unet_model.py - the plain 2D U-Net used as a non-generative baseline (5 levels, 64 to 1024 channels, batch norm)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def conv(a, b):
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True),
                         nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True))


class Up(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.c = nn.Conv2d(a, b, 3, padding=1)

    def forward(self, x):
        return self.c(F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False))


class UNet(nn.Module):
    def __init__(self, w=(64, 128, 256, 512, 1024)):
        super().__init__()
        self.down = nn.ModuleList(conv(a, b) for a, b in zip((1,) + w[:-1], w))
        self.up = nn.ModuleList(Up(b, a) for a, b in zip(w[:-1], w[1:]))
        self.dec = nn.ModuleList(conv(2 * a, a) for a in w[:-1])
        self.out = nn.Conv2d(w[0], 1, 1)

    def forward(self, x):
        skips = []
        for i, d in enumerate(self.down):
            x = d(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        for i in range(len(self.up) - 1, -1, -1):
            x = self.dec[i](torch.cat([self.up[i](x), skips[i]], 1))
        return torch.tanh(self.out(x))


def load(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = UNet()
    net.load_state_dict(ck["model"], strict=True)
    return net.to(device).eval(), int(ck["epoch"])
