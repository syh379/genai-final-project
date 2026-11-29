# Handoff: matched-2k classifier results

Full write-up and figures: [results/README_matched_2k.md](../results/README_matched_2k.md).

## Why we ran it
In C3, the classifier trains on all 8,215 real images, but the DDPMs only ever saw the 2k subset.
Synthetic data can't add much when the classifier already has 4× more real data than the
generator did; gap came out worst there. So here the classifier trains on the **same 2k subset
the DDPMs saw**, and the rare classes are filled to 250 each (+791 images, same per-class ratios
as C3). Everything else is C1's recipe, 5 seeds (42–46).

## Result
| added to 2k real | copies in added set | balanced acc | macro-F1 |
|---|---|---|---|
| nothing | – | 0.357 ± 0.055 | 0.371 ± 0.045 |
| duplicated real images | – | 0.449 ± 0.039 | 0.418 ± 0.014 |
| linear samples | 99.2% | 0.424 ± 0.059 | 0.403 ± 0.055 |
| cosine samples | 100% | 0.465 ± 0.048 | 0.428 ± 0.066 |
| sigmoid samples | 98.0% | 0.444 ± 0.059 | 0.431 ± 0.050 |
| gap samples | 24.7% | 0.484 ± 0.037 | 0.453 ± 0.027 |
| gap samples, copies dropped | 0% | **0.507 ± 0.040** | 0.452 ± 0.036 |

- **Linear, cosine and sigmoid are no better than duplicating real images.** Their samples are
  98–100% copies (colour-invariant), so they behave like duplicates.
- **Only gap beats duplication** (4 of 5 seeds on both metrics), and its non-copies alone do at
  least as well. This reverses C3, which supports the explanation above.
- **Changing the schedule doesn't help; not training on the noise band does.** Cosine spends 438
  steps in the band and sigmoid 249, and both still copy; gap trains on 0 and copies far less.

**Caveat:** each gain is about one sd. Best p = 0.05 (gap, macro-F1, paired by seed), out of 12
comparisons. Say "consistent direction, not yet significant." The df test class has only 8 images.

## Using it
- Code: `classification/train_c1.py` now has `--subset`, and falls back to the Mac GPU (MPS).
  CUDA behaviour is unchanged.
- Rerun or extend: `bash classification/run_matched_2k.sh` (skips finished runs). Figures:
  `python tools/figures_matched_2k.py`.
- To add a new synthetic source (compress0.5, a γ value, an earlier checkpoint):
  ```bash
  python tools/gen_synth.py --ckpt <ckpt> --out synthetic_sets_2k/<name> --counts 184,141,20,225,0,0,221
  ```
  then add `<name>` to the arm list in `run_matched_2k.sh`. On a Mac, `tools/gen_synth.py` on main
  still falls back to CPU (days), so use Varun's `gen_synth_with_mps.py` until he pushes the MPS
  change, with `--bs 128` (350 runs out of memory). Generation takes about 1 h on an M4 Pro.
- These runs were on the Mac (MPS). Compare arms with each other, not with the CUDA C1–C4 numbers.
- The sigmoid set was generated on MPS from Varun's checkpoint, so it isn't bit-identical to a
  CUDA set.

## Suggested next
1. 5 more seeds for duplication, gap and gap-without-copies, to firm up the one result that matters
   (about 1.6 h on the Mac).
2. Add the low-memorization sources as they're ready (compress0.5, the γ sweep, linear ep1000/2000)
   to fill in the middle of the memorization axis.
3. Put a quality number next to each memorization rate, so lower quality isn't read as a
   memorization effect.
