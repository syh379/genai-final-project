import argparse
import os
import pickle
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "diffusion"))
from common import NUM_CLASSES, save_grid, to_uint8

p = argparse.ArgumentParser()
p.add_argument("--snapshot", required=True, help="network-snapshot-*.pkl")
p.add_argument("--out", help="defaults to samples_ep{N}.npz next to the snapshot")
p.add_argument("--n_per_class", type=int, default=100)
p.add_argument("--bs", type=int, default=350)
p.add_argument("--steps", type=int, default=18)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()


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


device = torch.device("cuda")
with open(args.snapshot, "rb") as f:
    data = pickle.load(f)
net = data["ema"].to(device)
n_train = data["dataset_kwargs"]["max_size"]
epoch = round(data["cur_nimg"] / n_train)

labels = np.repeat(np.arange(NUM_CLASSES), args.n_per_class)
gen = torch.Generator().manual_seed(args.seed)
out = []
t0 = time.time()
with torch.no_grad():
    for y in torch.from_numpy(labels).split(args.bs):
        latents = torch.randn(len(y), 3, 32, 32, generator=gen).to(device)
        onehot = torch.eye(NUM_CLASSES, device=device)[y.to(device)]
        out.append(to_uint8(edm_sampler(net, latents, onehot, args.steps).float()))
seconds = time.time() - t0
images = np.concatenate(out)

path = args.out or os.path.join(os.path.dirname(args.snapshot), f"samples_ep{epoch}.npz")
np.savez(path, images=images, labels=labels, epoch=epoch, step=data["cur_nimg"],
         inference_steps=args.steps, seed=args.seed, seconds=seconds, device=torch.cuda.get_device_name())
save_grid(images, labels, path.replace(".npz", ".png"))
print(f"{len(images)} samples at epoch {epoch} in {seconds:.1f}s -> {path}")
