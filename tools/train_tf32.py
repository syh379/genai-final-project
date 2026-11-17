"""Run diffusion/train.py in fp32 with TF32 matmuls enabled, without editing her file.

Author: Varun Chandra.

Cady's train.py offers fp32 or fp16 (`--amp`), and her reference runs -- the 70-image positive
control and the R1 timing test -- were fp32. We keep fp32 so the only intended difference from
her R2 is model width. TF32 is a matmul precision setting on Ampere, not a change of dtype:
storage and the optimizer stay fp32. Her code never sets the flag, so the default (off for
matmul) applies; this launcher turns it on for both of our runs, width 128 and width 64, so the
comparison between them is still one difference.

Every argument is forwarded to train.py untouched.

  python tools/train_tf32.py --base 128 --out runs/r2_width128 ...

Run from the repo root so train.py's default relative paths (data/, configs/) resolve.
"""
import runpy
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parent.parent
TRAIN = REPO / "diffusion" / "train.py"

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
print(f"[tf32] matmul.allow_tf32={torch.backends.cuda.matmul.allow_tf32} "
      f"cudnn.allow_tf32={torch.backends.cudnn.allow_tf32}", flush=True)

# train.py does `from common import ...`, which relies on its own directory being importable.
# Running it through runpy skips the usual sys.path[0] insertion, so do it explicitly.
sys.path.insert(0, str(TRAIN.parent))
sys.argv = [str(TRAIN)] + sys.argv[1:]
runpy.run_path(str(TRAIN), run_name="__main__")
