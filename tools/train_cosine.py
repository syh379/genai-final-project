"""Run diffusion/train.py with the cosine beta schedule, without editing her file.

Author: Varun Chandra.

Her train.py already takes `--schedule cosine` and maps it through
common.SCHEDULES = {"linear": "linear", "cosine": "squaredcos_cap_v2"}, so no code change
is needed to train a cosine model. This wrapper exists only to (a) turn on TF32 like
tools/train_tf32.py, and (b) make the training scheduler observable: it wraps
common.make_scheduler so the betas actually used for training are printed once, rather
than taken on trust.

Sampling needs no fix either. diffusion/sample.py does:

    cfg   = ckpt["config"]            # train.py saves vars(args), which includes "schedule"
    sched = make_scheduler(cfg["schedule"])

so it rebuilds the scheduler from the checkpoint's own config and a cosine checkpoint is
sampled with cosine. This was verified before the run, not assumed -- see
tools/verify_cosine.py.

  python tools/train_cosine.py --base 128 --schedule cosine --out runs/r2_width128_cosine ...
"""
import runpy
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parent.parent
TRAIN = REPO / "diffusion" / "train.py"
sys.path.insert(0, str(TRAIN.parent))

import common  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
print(f"[tf32] matmul.allow_tf32={torch.backends.cuda.matmul.allow_tf32} "
      f"cudnn.allow_tf32={torch.backends.cudnn.allow_tf32}", flush=True)

_orig = common.make_scheduler


def _loud_make_scheduler(schedule):
    s = _orig(schedule)
    b = s.betas
    probe = [0, 1, 100, 250, 500, 750, 999]
    print(f"[train-scheduler] schedule={schedule!r} -> "
          f"beta_schedule={s.config.beta_schedule!r} steps={s.config.num_train_timesteps}",
          flush=True)
    print("[train-scheduler] betas " +
          "  ".join(f"t={t}:{b[t].item():.6f}" for t in probe), flush=True)
    return s


common.make_scheduler = _loud_make_scheduler

sys.argv = [str(TRAIN)] + sys.argv[1:]
runpy.run_path(str(TRAIN), run_name="__main__")
