import os, sys, csv, math, torch, copy
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torchvision.utils import save_image
from pytorch_msssim import ssim as ssim_fn
from tqdm import tqdm

sys.path.append(os.path.dirname(__file__))
from scripts.unet import ConditionalUNet
from scripts.diffusion import DDPM
from scripts.dataset import MRICTDataset

DEVICE       = 'cuda:0'
BASE_DIR     = '/media/rvcse22/CSERV/SVARA/diffusion_model'
DATA_MRI     = '/media/rvcse22/CSERV/SVARA/processed/brain/train/mri'
DATA_CT      = '/media/rvcse22/CSERV/SVARA/processed/brain/train/ct'
BATCH_SIZE   = 8
EPOCHS       = 150
LR           = 2e-5
T            = 1000
SAVE_EVERY   = 5
SAMPLE_EVERY = 1
EMA_DECAY    = 0.9999

ckpt_dir   = os.path.join(BASE_DIR, 'checkpoints')
output_dir = os.path.join(BASE_DIR, 'outputs')
log_path   = os.path.join(BASE_DIR, 'logs', 'metrics_log.csv')
os.makedirs(ckpt_dir,   exist_ok=True)
os.makedirs(output_dir, exist_ok=True)
os.makedirs(os.path.dirname(log_path), exist_ok=True)

model     = ConditionalUNet(base_dim=64, time_dim=256).to(DEVICE)
ema_model = copy.deepcopy(model).to(DEVICE)
for p in ema_model.parameters():
    p.requires_grad_(False)

def update_ema(ema, model, decay=EMA_DECAY):
    with torch.no_grad():
        for ep, mp in zip(ema.parameters(), model.parameters()):
            ep.data.mul_(decay).add_(mp.data, alpha=1 - decay)

ddpm      = DDPM(T=T, device=DEVICE)
opt       = AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
scheduler = CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=1e-6)
scaler    = torch.amp.GradScaler('cuda', init_scale=512)

dataset = MRICTDataset(DATA_MRI, DATA_CT)
loader  = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True,
                     num_workers=4, pin_memory=True, drop_last=True)

start_epoch = 0
latest = os.path.join(ckpt_dir, 'latest.pth')
if os.path.exists(latest):
    ckpt = torch.load(latest, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt['model'])
    ema_model.load_state_dict(ckpt['ema'])
    opt.load_state_dict(ckpt['opt'])
    start_epoch = ckpt['epoch'] + 1
    print(f'Resumed from epoch {start_epoch}')

log_exists = os.path.exists(log_path)
log_file   = open(log_path, 'a', newline='')
writer     = csv.writer(log_file)
if not log_exists:
    writer.writerow(['epoch','loss','val_ssim','val_psnr_dB','val_mae_HU'])

def compute_metrics(fake_ct, real_ct):
    fake_01  = (fake_ct + 1) / 2
    real_01  = (real_ct + 1) / 2
    val_ssim = ssim_fn(fake_01, real_01, data_range=1.0, size_average=True).item()
    mse      = F.mse_loss(fake_01, real_01).item()
    val_psnr = 10 * math.log10(1.0 / (mse + 1e-8))
    fake_hu  = fake_01 * 3000 - 1000
    real_hu  = real_01 * 3000 - 1000
    val_mae  = torch.mean(torch.abs(fake_hu - real_hu)).item()
    return val_ssim, val_psnr, val_mae

for epoch in range(start_epoch, EPOCHS):
    model.train()
    epoch_loss  = 0.0
    valid_steps = 0
    loop = tqdm(loader, desc=f'Epoch {epoch+1}/{EPOCHS}')

    for mri, ct in loop:
        mri, ct = mri.to(DEVICE), ct.to(DEVICE)

        # Skip bad batches
        if torch.isnan(mri).any() or torch.isnan(ct).any():
            continue

        t = torch.randint(0, T, (mri.shape[0],), device=DEVICE)

        with torch.amp.autocast('cuda'):
            x_noisy, noise = ddpm.q_sample(ct, t)
            pred_noise     = model(x_noisy, t, mri)
            loss_mse       = F.mse_loss(pred_noise, noise)

            # x0 prediction for structural loss
            sqrt_ab        = ddpm.sqrt_alpha_bar[t][:, None, None, None]
            sqrt_1mab      = ddpm.sqrt_one_minus_alpha_bar[t][:, None, None, None]
            x0_pred        = (x_noisy - sqrt_1mab * pred_noise) / sqrt_ab.clamp(min=1e-5)
            x0_pred        = x0_pred.clamp(-1, 1)
            loss_x0        = F.l1_loss(x0_pred, ct)

            loss = loss_mse + 0.3 * loss_x0

        # NaN protection — skip bad batches entirely
        if torch.isnan(loss) or torch.isinf(loss):
            print(f'  [warn] NaN/Inf loss at step, skipping')
            opt.zero_grad(set_to_none=True)
            continue

        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)

        # Check gradients for NaN before stepping
        grad_ok = all(
            p.grad is not None and not torch.isnan(p.grad).any()
            for p in model.parameters() if p.requires_grad
        )
        if not grad_ok:
            print(f'  [warn] NaN gradient, skipping step')
            opt.zero_grad(set_to_none=True)
            scaler.update()
            continue

        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        scaler.step(opt)
        scaler.update()
        update_ema(ema_model, model)

        epoch_loss  += loss_mse.item()
        valid_steps += 1
        loop.set_postfix(mse=f'{loss_mse.item():.4f}',
                         x0=f'{loss_x0.item():.4f}')

    scheduler.step()
    avg_loss = epoch_loss / max(valid_steps, 1)
    val_ssim, val_psnr, val_mae = 0.0, 0.0, 0.0

    if (epoch + 1) % SAMPLE_EVERY == 0:
        ema_model.eval()
        with torch.no_grad():
            try:
                fake_ct = ddpm.sample(ema_model, mri[:4], steps=50)
                if not torch.isnan(fake_ct).any():
                    val_ssim, val_psnr, val_mae = compute_metrics(fake_ct, ct[:4])
                    pairs = []
                    for i in range(min(4, mri.shape[0])):
                        pairs.extend([mri[i:i+1], fake_ct[i:i+1], ct[i:i+1]])
                    grid = torch.cat(pairs, dim=0)
                    save_image((grid + 1) / 2,
                               os.path.join(output_dir, f'epoch_{epoch+1:03d}.png'),
                               nrow=3, padding=2)
            except Exception as e:
                print(f'  [warn] Sampling failed: {e}')

    print(f'Epoch {epoch+1} | Loss: {avg_loss:.5f} | '
          f'SSIM: {val_ssim:.4f} | PSNR: {val_psnr:.2f}dB | MAE: {val_mae:.1f}HU')
    writer.writerow([epoch+1, round(avg_loss,5), round(val_ssim,4),
                     round(val_psnr,2), round(val_mae,1)])
    log_file.flush()

    ckpt_data = {
        'model': model.state_dict(),
        'ema':   ema_model.state_dict(),
        'opt':   opt.state_dict(),
        'epoch': epoch
    }
    if (epoch + 1) % SAVE_EVERY == 0:
        torch.save(ckpt_data,
                   os.path.join(ckpt_dir, f'epoch_{epoch+1:03d}.pth'))
    torch.save(ckpt_data, latest)

log_file.close()
print('Training complete.')
