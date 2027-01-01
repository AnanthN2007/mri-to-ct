import torch
import numpy as np


class DDPM:
    def __init__(self, T=1000, device='cuda'):
        self.T      = T
        self.device = device

        # Cosine noise schedule — much better than linear for medical images
        steps    = T + 1
        x        = torch.linspace(0, T, steps)
        alpha_bar = torch.cos(((x / T) + 0.008) / 1.008 * np.pi / 2) ** 2
        alpha_bar = alpha_bar / alpha_bar[0]
        betas     = 1 - (alpha_bar[1:] / alpha_bar[:-1])
        betas     = torch.clamp(betas, 0.0001, 0.9999).to(device)

        alphas    = 1.0 - betas
        alpha_bar = torch.cumprod(alphas, dim=0)

        self.betas                    = betas
        self.alphas                   = alphas
        self.alpha_bar                = alpha_bar
        self.sqrt_alpha_bar           = torch.sqrt(alpha_bar)
        self.sqrt_one_minus_alpha_bar = torch.sqrt(1.0 - alpha_bar)
        self.sqrt_recip_alpha         = torch.sqrt(1.0 / alphas)

    def q_sample(self, x0, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x0)
        a = self.sqrt_alpha_bar[t][:, None, None, None]
        b = self.sqrt_one_minus_alpha_bar[t][:, None, None, None]
        return a * x0 + b * noise, noise

    @torch.no_grad()
    def ddim_sample(self, model, cond, steps=50):
        """
        DDIM deterministic sampling — produces sharper images than DDPM sampling.
        """
        model.eval()
        x = torch.randn_like(cond)

        # Evenly spaced timesteps
        timesteps = torch.linspace(self.T - 1, 0, steps, dtype=torch.long)

        for i, t_val in enumerate(timesteps):
            t_val = t_val.item()
            t_next = timesteps[i + 1].item() if i + 1 < len(timesteps) else -1

            t_batch = torch.full((x.shape[0],), t_val,
                                 device=self.device, dtype=torch.long)

            pred_noise = model(x, t_batch, cond)

            alpha_bar_t = self.alpha_bar[int(t_val)]
            x0_pred     = (x - self.sqrt_one_minus_alpha_bar[int(t_val)] * pred_noise) \
                          / self.sqrt_alpha_bar[int(t_val)]
            x0_pred     = x0_pred.clamp(-1, 1)

            if t_next < 0:
                x = x0_pred
            else:
                alpha_bar_next = self.alpha_bar[int(t_next)]
                x = torch.sqrt(alpha_bar_next) * x0_pred + \
                    torch.sqrt(1 - alpha_bar_next) * pred_noise

        return x.clamp(-1, 1)

    @torch.no_grad()
    def sample(self, model, cond, steps=50):
        return self.ddim_sample(model, cond, steps=steps)
