# 791-image synthetic sets: γ = 1.5, γ = 2.0, and compress0.5

**From:** Varun · **Date:** 2026-11-29 · **For:** Cady

Three sets at the counts you asked for, generated on the A5000 so they match the existing
`synthetic_data/synthetic_sets/` (linear, cosine, gap, sigmoid) exactly in sampler, seed and class layout.

| set | checkpoint | γ | flagged pixel | flagged colour |
|---|---|---|---|---|
| `gamma1.5/` | linear w128 ep4000 | 1.5 | 575 / 791 | 707 / 791 (89.4%) |
| `gamma2.0/` | linear w128 ep4000 | 2.0 | 33 / 791 | **39 / 791 (4.9%)** |
| `compress05/` | compress0.5 w128 ep4000 | 1.0 | 480 / 791 | 751 / 791 (95.0%) |

Per-class counts, identical in all three: `[184, 141, 20, 225, 0, 0, 221]` = **791**.
Class order 0=akiec, 1=bcc, 2=bkl, 3=df, 4=mel, 5=nv, 6=vasc. `images.npy` is
`(791, 28, 28, 3)` uint8, `labels.npy` is `(791,)` int64 sorted by class, index-aligned.

Sampler for all three: full 1,000-step reverse process, **seed 0**, batch 350, class labels
passed throughout, scheduler rebuilt from each checkpoint's own stored config.

## The code change

You were right that `gen_synth.py` always sampled at γ = 1 — it called
`make_scheduler(cfg["schedule"])` with no γ. Added exactly the two lines you specified
(`--gamma` argument, passed into `make_scheduler`), plus γ recorded in `summary.json`.
Default is 1.0, and I re-ran the `--verify` check afterwards: it still reproduces your
`ratio.py` on all 11 linear checkpoints under both metrics, so nothing else moved.

## One thing to be careful with before using γ = 2.0

**γ = 2.0 flags only 4.9% under the colour-invariant metric, against 95.0% for compress0.5
and 89.4% for γ = 1.5.** That looks like a clean win, but the standalone γ sweep showed the
same thing and it is not yet established what it means: at γ = 2.0 the pixel and
colour-invariant numbers collapse *together* (0.053 and 0.057 on the 700-sample sweep),
whereas every other arm in this project separates them — sigmoid 0.64 / 0.97, gap 0.04 /
0.17. Two metrics agreeing at ~5% is what you would expect if nearest-neighbour distances
have become uninformative, i.e. the samples no longer resemble the data, rather than
copying being selectively avoided.

Varun is reviewing the grids (`runs/gamma_sweep/g2.0_g2.0.png`) and has not judged them.
Until that is settled, a downstream classifier gain from `gamma2.0/` should not be read as
"less memorization" — it may just be noise augmentation. `gamma1.5/` is the safer of the two
γ sets to lean on.

## Files per set

`images.npy`, `labels.npy`, `flag_pixel.npy`, `flag_color.npy` (the three you asked for plus
the pixel flags), `d1_*`/`d2_*`/`nn_index_*` for both metrics, `summary.json`, `grid.png`.
