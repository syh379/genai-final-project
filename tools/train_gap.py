"""Run diffusion/train.py with the gap timestep schedule, without editing her file.

Author: Varun Chandra.

Identical to tools/train_tf32.py -- fp32 with TF32 matmuls, her train.py run unmodified
through runpy -- plus the gap sampler from tools/gap_timesteps.py installed first, so
training never sees a timestep in [100, 350].

Inference is deliberately untouched: diffusion/sample.py builds its scheduler with all
1,000 steps from the checkpoint's own config, so the gap applies to training only, which
is the comparison Dodson et al. describe.

  python tools/train_gap.py --base 128 --out runs/r2_width128_gap ...
"""
import runpy
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parent.parent
TRAIN = REPO / "diffusion" / "train.py"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gap_timesteps  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
print(f"[tf32] matmul.allow_tf32={torch.backends.cuda.matmul.allow_tf32} "
      f"cudnn.allow_tf32={torch.backends.cudnn.allow_tf32}", flush=True)
gap_timesteps.install()

sys.path.insert(0, str(TRAIN.parent))
sys.argv = [str(TRAIN)] + sys.argv[1:]
runpy.run_path(str(TRAIN), run_name="__main__")
