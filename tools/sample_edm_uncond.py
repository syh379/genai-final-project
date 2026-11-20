"""Sample an unconditional EDM snapshot: flat 700 images, no class labels.

Author: Varun Chandra.

edm/sample.py cannot do this. It hardcodes DermaMNIST's 7 classes --
`labels = np.repeat(np.arange(NUM_CLASSES), n_per_class)` and
`onehot = torch.eye(NUM_CLASSES)[y]` -- and always passes class labels to the net. Our
CIFAR run is `--cond=0`, so `class_labels` must be None and 700 is a flat count rather than
7 x 100.

The `edm_sampler` below is copied verbatim from edm/sample.py (Gu's 18-step Heun sampler,
sigma_min 0.002, sigma_max 80, rho 7) so the sampling maths is byte-identical to hers. The
only differences are the label handling and the flat count. Her file is not modified.

One CPU generator seeded at 0 drives every latent, as in her script.

Labels are stored as -1 in the output .npz. memorization/ratio.py reads `labels` only to
build its per-class columns; -1 matches no class, so every mem_c* comes out NaN and the
overall mem_ratio -- the only meaningful figure for an unconditional model -- is unaffected.

  python tools/sample_edm_uncond.py --snapshot network-snapshot-XXXXXX.pkl
"""
import argparse
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

# EDM pickles its network by module path (torch_utils.persistence), so edm/ must be
# importable before unpickling. edm/sample.py gets this for free by living in that
# directory; this file does not.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "edm"))

p = argparse.ArgumentParser()
p.add_argument("--snapshot", required=True)
p.add_argument("--out", help="defaults to samples_ep{N}.npz next to the snapshot")
p.add_argument("--n", type=int, default=700, help="flat number of unconditional samples")
p.add_argument("--bs", type=int, default=350)
p.add_argument("--steps", type=int, default=18)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()


# ---- verbatim from edm/sample.py -----------------------------------------------------
def edm_sampler(net, latents, class_labels, num_steps, sigma_min=0.002, sigma_max=80, rho=7):
    sigma_min = max(sigma_min, net.sigma_min)
    sigma_max = min(sigma_max, net.sigma_max)
    i = torch.arange(num_steps, dtype=torch.float64, device=latents.device)
    t_steps = (sigma_max ** (1 / rho) + i / (num_steps - 1) * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
    t_steps = torch.cat([net.round_sigma(t_steps), torch.zeros_like(t_steps[:1])])
    x_next = latents.to(torch.float64) * t_steps[0]
    for i, (t_cur, t_next) in enumerate(zip(t_steps[:-1], t_steps[1:])):
        x_cur = x_next
        d_cur = (x_cur - net(x_cur, t_cur, class_labels).to(torch.float64)) / t_cur
        x_next = x_cur + (t_next - t_cur) * d_cur
        if i < num_steps - 1:
            d_prime = (x_next - net(x_next, t_next, class_labels).to(torch.float64)) / t_next
            x_next = x_cur + (t_next - t_cur) * (0.5 * d_cur + 0.5 * d_prime)
    return x_next
# --------------------------------------------------------------------------------------


def to_uint8_32(x):
    """EDM works in [-1,1] at the native 32x32; no DermaMNIST crop here."""
    return ((x + 1) * 127.5).round().clamp(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy()


device = torch.device("cuda")
with open(args.snapshot, "rb") as f:
    data = pickle.load(f)
net = data["ema"].to(device).eval()
n_train = data["dataset_kwargs"]["max_size"]
epoch = round(data["cur_nimg"] / n_train)

gen = torch.Generator().manual_seed(args.seed)
out, t0 = [], time.time()
with torch.no_grad():
    remaining = args.n
    while remaining > 0:
        b = min(args.bs, remaining)
        latents = torch.randn(b, net.img_channels, net.img_resolution, net.img_resolution,
                              generator=gen).to(device)
        out.append(to_uint8_32(edm_sampler(net, latents, None, args.steps).float()))
        remaining -= b
        print(f"  {sum(len(o) for o in out)}/{args.n} ({time.time() - t0:.0f}s)", flush=True)
images = np.concatenate(out)
seconds = time.time() - t0

path = args.out or os.path.join(os.path.dirname(args.snapshot), f"samples_ep{epoch}.npz")
np.savez(path, images=images, labels=np.full(len(images), -1, dtype=np.int64), epoch=epoch,
         step=data["cur_nimg"], inference_steps=args.steps, seed=args.seed, seconds=seconds,
         device=torch.cuda.get_device_name())
rows = [np.concatenate(list(images[r * 10:(r + 1) * 10]), axis=1) for r in range(7)]
Image.fromarray(np.concatenate(rows, axis=0)).resize((10 * 32 * 3, 7 * 32 * 3),
                                                     Image.NEAREST).save(path.replace(".npz", ".png"))
print(f"{len(images)} unconditional samples at epoch {epoch} in {seconds:.1f}s -> {path}")
