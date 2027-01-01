"""
03_benchmark.py - parameters, compute, speed and memory of the three models on one GPU.

Run it while nothing else uses the GPU, or the times are wrong.
  python 03_benchmark.py
Output: journal_results/benchmark.csv
"""
import time

import pandas as pd
import torch
from torch.utils.flop_counter import FlopCounterMode

import config as C
from svara import core

SLICES = 190                    # typical number of slices in one brain scan
STEPS = [10, 25, 50, 100]
sched = core.Schedule()


def sync():
    if core.DEVICE == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def seconds(fn, repeats):
    fn()                        # warm-up
    sync()
    t = time.perf_counter()
    for _ in range(repeats):
        fn()
    sync()
    return (time.perf_counter() - t) / repeats


def forward(model, net, b, steps, amp):
    x = torch.randn(b, 1, core.SIZE, core.SIZE, device=core.DEVICE)
    if model == "diffusion":
        return lambda: core.ddim(net, x, torch.randn_like(x), steps, sched, amp)

    def run():
        with torch.autocast(core.DEVICE, enabled=amp and core.DEVICE == "cuda"):
            return net(x)
    return run


rows = []
gpu = core.DEVICE == "cuda"
print(f"{core.gpu_name()}, PyTorch {torch.__version__}, batch {C.BATCH}, {SLICES} slices per scan\n")
for model in C.MODELS:
    net, epoch = core.load_net(model, C.checkpoint("original", model))
    params = sum(p.numel() for p in net.parameters())
    x = torch.randn(1, 1, core.SIZE, core.SIZE, device=core.DEVICE)
    fc = FlopCounterMode(display=False)
    with fc, torch.no_grad():
        net(x, torch.zeros(1, dtype=torch.long, device=core.DEVICE), x) if model == "diffusion" else net(x)
    gflops = fc.get_total_flops() / 1e9
    for steps in (STEPS if model == "diffusion" else [1]):
        for amp in ([False, True] if gpu else [False]):
            if gpu:
                torch.cuda.reset_peak_memory_stats()
            slow = model == "diffusion"
            one = seconds(forward(model, net, 1, steps, amp), 2 if slow else 50 if gpu else 2)
            many = seconds(forward(model, net, C.BATCH, steps, amp), 1 if slow else 20 if gpu else 1)
            rows.append({
                "model": model, "network_passes": steps, "precision": "mixed" if amp else "float32",
                "epoch": epoch, "params_M": round(params / 1e6, 2), "GFLOPs_per_slice": round(gflops * steps, 1),
                "ms_per_slice_batch1": round(one * 1e3, 2),
                "seconds_per_scan": round(many / C.BATCH * SLICES, 2),
                "peak_memory_GB": round(torch.cuda.max_memory_allocated() / 1e9, 2) if gpu else None,
                "gpu": core.gpu_name(), "batch": C.BATCH})
            r = rows[-1]
            print(f"{model:<10} passes {steps:>3}  {r['precision']:<8} {r['ms_per_slice_batch1']:>9} ms/slice "
                  f"{r['seconds_per_scan']:>8} s/scan  {r['peak_memory_GB']} GB", flush=True)
    del net
df = pd.DataFrame(rows)
df.to_csv(f"{C.OUT}/benchmark.csv", index=False)

prec = "mixed" if C.AMP and gpu else "float32"
d = df[(df.model == "diffusion") & (df.precision == prec)].set_index("network_passes").seconds_per_scan
per_pass = float(d.iloc[-1] / d.index[-1])
print(f"\nExpected diffusion time on this GPU:")
print(f"  01 volumes, 36 cases at {C.DDIM_STEPS} steps : {36 * per_pass * C.DDIM_STEPS / 3600:.1f} h")
print(f"  06 diffusion study, 6 cases        : {6 * per_pass * (sum(STEPS) + 4 * C.DDIM_STEPS) / 3600:.1f} h")
print(f"\nSaved {C.OUT}/benchmark.csv")
