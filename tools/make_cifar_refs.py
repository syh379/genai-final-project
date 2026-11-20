"""Emit a DermaMNIST-shaped npz + subset json for the CIFAR 2k set, so ratio.py runs unchanged.

Author: Varun Chandra.

memorization/ratio.py reads its training reference as

    idx   = np.array(json.load(open(args.subset))["indices"])
    train = np.load(args.npz)["train_images"][idx]

which is the DermaMNIST layout. Rather than fork her metric for CIFAR, this writes the same
two artefacts for the CIFAR subset: an npz whose `train_images` are exactly the 2,000 images
EDM trains on, and a subset json listing indices 0..1999. Her ratio.py then scores the CIFAR
run byte-for-byte the same way it scores the DermaMNIST runs, under both the pixel and
--demean metrics.

The images are read back out of the zip that dataset_size.py produced, not re-derived from
the tarball, so the reference set is provably the one the model saw.

  python tools/make_cifar_refs.py --zip data/edm/cifar10_2k.zip
"""
import argparse
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

p = argparse.ArgumentParser()
p.add_argument("--zip", default="data/edm/cifar10_2k.zip")
p.add_argument("--npz", default="data/cifar10_2k.npz")
p.add_argument("--subset", default="configs/subset_cifar2k.json")
args = p.parse_args()

with zipfile.ZipFile(args.zip) as z:
    meta = json.loads(z.read("dataset.json"))
    labels = dict(meta["labels"])
    names = sorted(n for n in z.namelist() if n.endswith(".png"))
    imgs = np.stack([np.array(Image.open(io.BytesIO(z.read(n))).convert("RGB")) for n in names])
    ys = np.array([labels[n] for n in names], dtype=np.int64)

assert imgs.shape[1:] == (32, 32, 3) and imgs.dtype == np.uint8, imgs.shape
counts = np.bincount(ys, minlength=10).tolist()
Path(args.npz).parent.mkdir(parents=True, exist_ok=True)
np.savez(args.npz, train_images=imgs, train_labels=ys[:, None])
json.dump({"source": args.zip, "size": len(imgs), "class_counts": counts,
           "note": "indices are positions in train_images; the whole set is the subset",
           "indices": list(range(len(imgs)))}, open(args.subset, "w"))
print(f"{len(imgs)} images {imgs.shape} class counts {counts}")
print(f"  wrote {args.npz} and {args.subset}")
