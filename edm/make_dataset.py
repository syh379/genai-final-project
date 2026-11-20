import argparse
import io
import json
import os
import sys
import zipfile

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "diffusion"))
from common import load_subset

p = argparse.ArgumentParser()
p.add_argument("--npz", default="data/dermamnist_corrected_28.npz")
p.add_argument("--subset", default="configs/subset_2k_seed42.json")
p.add_argument("--out", default="data/edm/subset_2k_seed42.zip")
args = p.parse_args()

images, labels = load_subset(args.npz, args.subset)
images = np.pad(images, ((0, 0), (2, 2), (2, 2), (0, 0)))
os.makedirs(os.path.dirname(args.out), exist_ok=True)
with zipfile.ZipFile(args.out, "w") as z:
    names = []
    for i, img in enumerate(images):
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format="png", compress_level=0)
        names.append(f"img{i:05d}.png")
        z.writestr(names[-1], buf.getvalue())
    z.writestr("dataset.json", json.dumps({"labels": [[n, int(y)] for n, y in zip(names, labels)]}))
print(f"{len(images)} images, class counts {np.bincount(labels).tolist()} -> {args.out}")
