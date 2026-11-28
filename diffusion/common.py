import json

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import DDPMScheduler, UNet2DModel
from PIL import Image

NUM_CLASSES = 7
SCHEDULES = {"linear": "linear", "cosine": "squaredcos_cap_v2", "sigmoid": "sigmoid"}


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def device_name(device):
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    return device.type


def load_subset(npz, subset):
    d = np.load(npz)
    idx = json.load(open(subset))["indices"]
    return d["train_images"][idx], d["train_labels"][idx, 0]


def to_tensor(images):
    x = torch.from_numpy(images).permute(0, 3, 1, 2).float() / 127.5 - 1
    return F.pad(x, (2, 2, 2, 2), value=-1)


def to_uint8(x):
    x = x[:, :, 2:30, 2:30]
    return ((x + 1) * 127.5).round().clamp(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy()


def make_model(base=64):
    return UNet2DModel(
        sample_size=32,
        in_channels=3,
        out_channels=3,
        layers_per_block=2,
        block_out_channels=(base, base * 2, base * 2, base * 2),
        down_block_types=("DownBlock2D", "AttnDownBlock2D", "DownBlock2D", "DownBlock2D"),
        up_block_types=("UpBlock2D", "UpBlock2D", "AttnUpBlock2D", "UpBlock2D"),
        num_class_embeds=NUM_CLASSES,
    )


def make_scheduler(schedule):
    return DDPMScheduler(num_train_timesteps=1000, beta_schedule=SCHEDULES[schedule])


def save_grid(images, labels, path, per_class=8):
    rows = []
    for c in range(NUM_CLASSES):
        imgs = list(images[labels == c][:per_class])
        imgs += [np.zeros_like(images[0])] * (per_class - len(imgs))
        rows.append(np.concatenate(imgs, axis=1))
    Image.fromarray(np.concatenate(rows, axis=0)).resize(
        (per_class * 28 * 3, NUM_CLASSES * 28 * 3), Image.NEAREST
    ).save(path)
