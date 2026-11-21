"""Pack a directory of generated PNGs into the .npz our ratio.py expects, plus raw .npy.

Author: Varun Chandra.

The images are exactly the ones Gu's generate_edm.py wrote, read back in seed order, so
Gu's metric and ours score an identical set. Raw arrays are written before any distance is
computed from them.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

imgdir, out_npz, epoch = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
files = sorted(imgdir.rglob("*.png"), key=lambda p: int(p.stem))
imgs = np.stack([np.array(Image.open(f).convert("RGB")) for f in files])
assert imgs.shape[1:] == (32, 32, 3), imgs.shape
np.save(out_npz.with_name(out_npz.stem + "_images.npy"), imgs)
np.savez(out_npz, images=imgs, labels=np.full(len(imgs), -1, dtype=np.int64), epoch=epoch,
         n=len(imgs), source=str(imgdir))
print(f"  packed {len(imgs)} PNGs -> {out_npz.name}")
