"""Confirm the scheduler is really cosine at training AND at sampling.

Author: Varun Chandra.

Takes a checkpoint produced by a cosine run and shows:
  1. linear and cosine betas differ (so the probe can tell them apart at all);
  2. the checkpoint's stored config says schedule="cosine";
  3. the scheduler diffusion/sample.py builds from that config is the cosine one --
     reproduced here with sample.py's own two lines, not a paraphrase.
"""
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "diffusion"))
from common import make_scheduler  # noqa: E402

PROBE = [0, 1, 100, 250, 500, 750, 999]


def row(tag, s):
    print(f"  {tag:<28} " + "  ".join(f"{s.betas[t].item():.6f}" for t in PROBE))


print("beta at t = " + "  ".join(f"{t:>8}" for t in PROBE))
lin, cos = make_scheduler("linear"), make_scheduler("cosine")
row("linear", lin)
row("cosine (squaredcos_cap_v2)", cos)
print(f"  identical? {torch.allclose(lin.betas, cos.betas)}")

if len(sys.argv) > 1:
    ckpt = torch.load(sys.argv[1], map_location="cpu")
    cfg = ckpt["config"]                       # exactly what sample.py reads
    s = make_scheduler(cfg["schedule"])        # exactly what sample.py builds
    print(f"\ncheckpoint {Path(sys.argv[1]).name}")
    print(f"  stored config schedule = {cfg['schedule']!r}, base = {cfg['base']}")
    print(f"  sample.py would build  : beta_schedule={s.config.beta_schedule!r}")
    row("scheduler used at sampling", s)
    same = torch.allclose(s.betas, cos.betas)
    print(f"  matches cosine? {same}  -> {'PASS' if same else 'FAIL'}")
    sys.exit(0 if same else 1)
