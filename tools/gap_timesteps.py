"""Shared core for the gap-schedule run: never train on timesteps in [GAP_LO, GAP_HI].

Author: Varun Chandra.

Cady's diffusion/train.py draws its training timesteps with exactly one call,

    t = torch.randint(0, sched.config.num_train_timesteps, (len(x0),), device=device)

and that is the only torch.randint in the file. The gap run therefore replaces
torch.randint with a wrapper that recognises precisely that call -- low == 0 and
high == NUM_TRAIN_TIMESTEPS -- and redraws it over the allowed set. Every other
torch.randint anywhere in the process is passed through untouched, and torch.randperm,
which train.py uses for batch shuffling, is never involved.

The remap is a shift, not a reject-and-resample loop, so it is exactly uniform over the
749 allowed values and costs the same as the original draw:

    u ~ Uniform{0 .. 748}
    t = u              if u < 100      -> covers 0..99    (100 values)
    t = u + 251        otherwise       -> covers 351..999 (649 values)

Both this module and tools/check_gap_sampling.py use the same function, so the unit
check exercises the code the training run actually uses.
"""
import torch

NUM_TRAIN_TIMESTEPS = 1000
GAP_LO = 100           # first excluded timestep
GAP_HI = 350           # last excluded timestep (inclusive)
GAP_WIDTH = GAP_HI - GAP_LO + 1          # 251 excluded values
N_ALLOWED = NUM_TRAIN_TIMESTEPS - GAP_WIDTH   # 749

_orig_randint = torch.randint
_calls = {"patched": 0, "passthrough": 0}


def gap_randint(*args, **kwargs):
    """torch.randint, but the (0, 1000, size) call used for training timesteps skips the gap."""
    if len(args) >= 3 and args[0] == 0 and args[1] == NUM_TRAIN_TIMESTEPS:
        size = args[2]
        u = _orig_randint(0, N_ALLOWED, size, **kwargs)
        _calls["patched"] += 1
        return torch.where(u < GAP_LO, u, u + GAP_WIDTH)
    _calls["passthrough"] += 1
    return _orig_randint(*args, **kwargs)


def install():
    torch.randint = gap_randint
    print(f"[gap] torch.randint patched: training timesteps exclude "
          f"[{GAP_LO}, {GAP_HI}] ({GAP_WIDTH} of {NUM_TRAIN_TIMESTEPS} values); "
          f"{N_ALLOWED} allowed", flush=True)


def stats():
    return dict(_calls)
