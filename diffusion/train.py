import argparse
import json
import math
import os
import time

import torch
import torch.nn.functional as F
from diffusers.training_utils import EMAModel

from common import device_name, get_device, load_subset, make_model, make_scheduler, to_tensor

p = argparse.ArgumentParser()
p.add_argument("--npz", default="data/dermamnist_corrected_28.npz")
p.add_argument("--subset", required=True)
p.add_argument("--out", required=True)
p.add_argument("--schedule", default="linear", choices=["linear", "cosine", "sigmoid"])
p.add_argument("--skip", help="lo,hi: skip these timesteps in training")
p.add_argument("--base", type=int, default=64)
p.add_argument("--bs", type=int, default=128)
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--warmup", type=int, default=500)
p.add_argument("--ema", type=float, default=0.9999)
p.add_argument("--epochs", type=int, default=4000)
p.add_argument("--ckpt_epochs", default="100,250,500,1000,1500,2000,3000,4000")
p.add_argument("--save_every", type=int, default=50, help="epochs between resumable saves")
p.add_argument("--max_steps", type=int, help="stop early, for throughput tests")
p.add_argument("--amp", action="store_true", help="fp16 mixed precision (CUDA only)")
p.add_argument("--seed", type=int, default=42)
args = p.parse_args()

os.makedirs(args.out, exist_ok=True)
torch.manual_seed(args.seed)
device = get_device()
amp = args.amp and device.type == "cuda"

images, labels = load_subset(args.npz, args.subset)
x_all = to_tensor(images).to(device)
y_all = torch.from_numpy(labels).long().to(device)
n = len(x_all)
steps_per_epoch = math.ceil(n / args.bs)
ckpt_epochs = {int(e) for e in args.ckpt_epochs.split(",")}

model = make_model(args.base).to(device)
ema = EMAModel(model.parameters(), decay=args.ema, use_ema_warmup=True)
ema.to(device)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
scaler = torch.amp.GradScaler(enabled=amp)
sched = make_scheduler(args.schedule)
alphas_cumprod = sched.alphas_cumprod.to(device)
timesteps = torch.arange(sched.config.num_train_timesteps, device=device)
if args.skip:
    lo, hi = map(int, args.skip.split(","))
    timesteps = timesteps[(timesteps < lo) | (timesteps > hi)]

state_path = os.path.join(args.out, "last.pt")
start_epoch, step, elapsed = 0, 0, 0.0
if os.path.exists(state_path):
    s = torch.load(state_path, map_location=device)
    model.load_state_dict(s["model"])
    ema.load_state_dict(s["ema"])
    opt.load_state_dict(s["opt"])
    scaler.load_state_dict(s["scaler"])
    start_epoch, step, elapsed = s["epoch"], s["step"], s["elapsed"]
    print(f"resumed from epoch {start_epoch}, step {step}")
else:
    config = vars(args) | {
        "device": device_name(device),
        "n_train": n,
        "steps_per_epoch": steps_per_epoch,
        "params": sum(q.numel() for q in model.parameters()),
    }
    json.dump(config, open(os.path.join(args.out, "config.json"), "w"), indent=1)
    print(json.dumps(config, indent=1))

log = open(os.path.join(args.out, "log.csv"), "a")
if step == 0:
    log.write("epoch,step,loss,elapsed_s\n")


def save_state(epoch):
    torch.save({
        "model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
        "scaler": scaler.state_dict(), "epoch": epoch, "step": step, "elapsed": elapsed,
    }, state_path + ".tmp")
    os.replace(state_path + ".tmp", state_path)


def save_ckpt(epoch):
    ema.store(model.parameters())
    ema.copy_to(model.parameters())
    torch.save({"model": model.state_dict(), "config": vars(args), "epoch": epoch, "step": step},
               os.path.join(args.out, f"ckpt_ep{epoch}.pt"))
    ema.restore(model.parameters())


model.train()
for epoch in range(start_epoch + 1, args.epochs + 1):
    t0 = time.time()
    total = 0.0
    for idx in torch.randperm(n, device=device).split(args.bs):
        x0, y = x_all[idx], y_all[idx]
        noise = torch.randn_like(x0)
        t = timesteps[torch.randint(0, len(timesteps), (len(x0),), device=device)]
        a = alphas_cumprod[t].view(-1, 1, 1, 1)
        xt = a.sqrt() * x0 + (1 - a).sqrt() * noise

        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            pred = model(xt, t, class_labels=y).sample
        loss = F.mse_loss(pred.float(), noise)

        for g in opt.param_groups:
            g["lr"] = args.lr * min(1.0, (step + 1) / args.warmup)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        ema.step(model.parameters())
        step += 1
        total += loss.item()

    elapsed += time.time() - t0
    log.write(f"{epoch},{step},{total / steps_per_epoch:.5f},{elapsed:.1f}\n")
    log.flush()
    if epoch % 10 == 0:
        print(f"epoch {epoch} step {step} loss {total / steps_per_epoch:.4f} "
              f"{elapsed / step:.3f}s/step")

    if epoch in ckpt_epochs:
        save_ckpt(epoch)
    if args.max_steps and step >= args.max_steps:
        print(f"{step} steps in {elapsed:.1f}s ({elapsed / step:.3f}s/step)")
        break
    if epoch % args.save_every == 0 or epoch == args.epochs:
        save_state(epoch)
