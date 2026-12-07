import argparse
import time

import numpy as np
import torch

from common import NUM_CLASSES, device_name, get_device, make_model, make_scheduler, save_grid, to_uint8

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True)
p.add_argument("--out", help="defaults to the checkpoint path with samples_ prefix")
p.add_argument("--n_per_class", type=int, default=100)
p.add_argument("--bs", type=int, default=350)
p.add_argument("--steps", type=int, default=1000)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--gamma", type=float, default=1.0)
p.add_argument("--classes", default=",".join(str(c) for c in range(NUM_CLASSES)),
               help="comma-separated class ids to sample; default all seven")
args = p.parse_args()

device = get_device()
ckpt = torch.load(args.ckpt, map_location=device)
cfg = ckpt["config"]
model = make_model(cfg["base"]).to(device).eval()
model.load_state_dict(ckpt["model"])
sched = make_scheduler(cfg["schedule"], gamma=args.gamma)
sched.set_timesteps(args.steps)

labels = np.repeat([int(c) for c in args.classes.split(",")], args.n_per_class)
gen = torch.Generator().manual_seed(args.seed)
out = []
t0 = time.time()
with torch.no_grad():
    for y in torch.from_numpy(labels).split(args.bs):
        y = y.to(device)
        x = torch.randn(len(y), 3, 32, 32, generator=gen).to(device)
        for t in sched.timesteps:
            eps = model(x, t.to(device), class_labels=y).sample
            x = sched.step(eps, t, x, generator=gen).prev_sample
        out.append(to_uint8(x))
seconds = time.time() - t0
images = np.concatenate(out)

path = args.out or args.ckpt.replace("ckpt_", "samples_").replace(".pt", ".npz")
if args.gamma != 1:
    path = path.replace(".npz", f"_g{args.gamma}.npz")
np.savez(path, images=images, labels=labels, epoch=ckpt["epoch"], step=ckpt["step"],
         inference_steps=args.steps, seed=args.seed, gamma=args.gamma, seconds=seconds, device=device_name(device))
save_grid(images, labels, path.replace(".npz", ".png"))
print(f"{len(images)} samples at epoch {ckpt['epoch']} in {seconds:.1f}s -> {path}")
