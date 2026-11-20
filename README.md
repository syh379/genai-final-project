# DermaMNIST-C DDPM Project Baseline 

**Team:** Cady, Nandini, Varun 

## Goal

Study **memorization in class-conditional diffusion models** on DermaMNIST-C. Our first goal is a working **linear-noise-schedule DDPM** and an interpretable memorization measurement. Downstream **ResNet-18 classification** is a secondary evaluation of whether generated images add value beyond simpler augmentation.

**By the midway report, we are aiming for:** (1) real-data classifier results, (2) a trained DDPM with preliminary samples, (3) at least an initial memorization measurement, and (4) a clearly documented literature-replication attempt/plan. 

## Shared resources

| Resource | Link / note |
|---|---|
| Corrected dataset | [DermaMNIST-C (Zenodo)](https://zenodo.org/records/12739457) - use the corrected release, **not** original DermaMNIST |
| Corrected-dataset paper + classifier code | [Corrected Skin Image Datasets](https://github.com/kakumarabhishek/Corrected-Skin-Image-Datasets) |
| MedMNIST reference | [MedMNIST](https://medmnist.com/) and [MedMNIST GitHub](https://github.com/MedMNIST/MedMNIST) |
| DDPM implementation | [Diffusers `UNet2DModel`](https://huggingface.co/docs/diffusers/api/models/unet2d) |
| Noise scheduler | [Diffusers `DDPMScheduler`](https://huggingface.co/docs/diffusers/api/schedulers/ddpm) |
| Training example | [Diffusers unconditional image-generation example](https://github.com/huggingface/diffusers/tree/main/examples/unconditional_image_generation) - adapt to class conditioning; not class-conditional out of the box |
| Memorization literature + code | [Gu et al., *On Memorization in Diffusion Models* (DiffMemorize)](https://github.com/sail-sg/DiffMemorize) · [paper](https://arxiv.org/abs/2310.02664) |
| Noise-schedule motivation | [Nichol & Dhariwal, *Improved DDPMs*](https://arxiv.org/abs/2102.09672) |
| DDPM foundation | [Ho et al., *Denoising Diffusion Probabilistic Models*](https://arxiv.org/abs/2006.11239) |
| Intermediate-noise memorization | [Dodson et al., 2026](https://arxiv.org/abs/2602.17846) |


### Member 1: Classification controls

**Owner:** Nandini

**Purpose:** Establish the real-only classifier baseline and test inexpensive alternatives to synthetic augmentation.

- **Dataset:** DermaMNIST-C official splits, all available training images; evaluation on validation/test as appropriate.
- **Model:** ResNet-18, preferably matching the [corrected-dataset benchmark implementation](https://github.com/kakumarabhishek/Corrected-Skin-Image-Datasets) and its preprocessing/training recipe.
- **Environment:** Python + PyTorch + torchvision + scikit-learn; record versions and GPU.
- **Runs:**
  - **C1 (required):** Real training images only.
  - **C2 (required if feasible):** Same images with minority-class oversampling; keep architecture and training/evaluation protocol fixed.
  - **C3 (stretch):** Conventional training-only augmentation (mild rotations/flips/brightness changes).
- **Metrics:** Accuracy, **macro-F1**, balanced accuracy, macro-AUC (where supported), per-class recall; report mean/std across seeds if time permits.
- **Deliverables:** Classifier result table, configuration, training time, comparison with the published corrected-dataset ResNet-18 benchmark. Clearly state any differences from its protocol.

**Done for midway:** At minimum, one trained real-only classifier with evaluated metrics and a documented published-result comparison. C2/C3 are valuable controls but should not block submission.

### Member 2: Linear DDPM baseline

**Owner:** Cady

**Purpose:** Train a small class-conditional diffusion model and generate samples for memorization analysis.

- **Dataset:** Start with a **fixed, stratified 2,000-image subset** of the corrected training split; preserve IDs and class counts. Expand only after the pipeline works.
- **Model:** Hugging Face [`UNet2DModel`](https://huggingface.co/docs/diffusers/api/models/unet2d), using `num_class_embeds=7` and passing `class_labels` in training **and** sampling.
- **Scheduler:** [`DDPMScheduler`](https://huggingface.co/docs/diffusers/api/schedulers/ddpm), `num_train_timesteps=1000`, `beta_schedule="linear"`.
- **Proposed pilot configuration (adjust after throughput test):** RGB 28×28 padded consistently to 32×32; small U-Net (~64 base channels); AdamW, LR `1e-4`; batch size 64–128 as GPU memory permits; mixed precision if supported; seed 42.
- **Training:** First benchmark 300–500 steps; aim for up to **20,000 optimizer steps**, with checkpoints around 2K/5K/10K/20K if feasible. **Optimizer steps are not diffusion timesteps.**
- **Sampling:** Generate ~200–500 labeled images per available checkpoint initially; record the **number of denoising inference steps** and sampling time.
- **Deliverables:** Loss-versus-training-step plot, sample grids, saved checkpoints/configs, training/sampling runtime, and generated samples with labels for Member 3.

**Done for midway:** Working training + inference, at least one saved checkpoint (aim for checkpointing regularly if time permits so we can try to replicate the memorization curve downstream), example samples, and measured compute. A full memorization curve is a stretch goal.

**Code (`diffusion/`):** `make_subset.py` → `configs/subset_2k_seed42.json` (subset IDs, committed), `train.py` (resumable, saves EMA checkpoints at `--ckpt_epochs`), `sample.py` (writes `samples_ep{N}.npz` with `images` uint8 `(N,28,28,3)` cropped back to 28×28 and `labels`), `plot_loss.py`. Memorization ratio: `memorization/ratio.py`. Colab driver: `diffusion/colab_baseline.ipynb`. `run_r2.sh` runs R2 locally and is safe to rerun. `edm/` has Gu et al.'s EDM code set up for the same 2k run; open `edm/colab_edm.ipynb` on Colab. Results and status: [docs/handoff_R2_colab.md](docs/handoff_R2_colab.md).

```bash
python diffusion/train.py --subset configs/subset_2k_seed42.json --out runs/linear_2k --amp
python diffusion/sample.py --ckpt runs/linear_2k/ckpt_ep1000.pt
```

Note: the Zenodo `dermamnist_corrected_28.npz` split is 8,215 / 573 / 1,227, not the 8,208 / 575 / 1,232 quoted in the proposal.

### Member 3: Memorization evaluation + literature-replication check

**Owner:** Varun

**Purpose:** Measure copying in Member 2's generated images and determine what can reasonably be reproduced from the literature.

- **Dataset:** Compare DDPM samples only against the **exact training subset used for that DDPM checkpoint**, using matching image preprocessing/resolution.
- **Evaluator:** For each generated image, compute distances to training images; let `d1` and `d2` be nearest and second-nearest distances. Report the fraction satisfying **`d1 / d2 < 1/3`**, consistent with the proposed memorization metric. Specify distance space (e.g., pixels vs features), edge-case handling, and sample count.
- **Sanity checks:** Exact training-image copies should be flagged when second-neighbor distance is positive; check duplicates/ties and random or unrelated samples. Save nearest-neighbor image pairs.
- **Literature:** Review [Gu et al.](https://arxiv.org/abs/2310.02664) and [their code](https://github.com/sail-sg/DiffMemorize). Document their original dataset, architecture, metric, training budget and reported trend. Assess feasibility of reproducing a specific published result.
- **Deliverables:** Metric code and tests; preliminary memorization result(s) for Member 2's checkpoints; nearest-neighbor visualization; literature comparison/feasibility note.

## What we will report at midway

| Item | Source | Status |
|---|---|---|
| Real-only ResNet-18 result and published benchmark comparison | Nandini | TODO |
| Oversampling / traditional augmentation controls (if completed) | Nandii | TODO |
| Linear DDPM setup, loss, sample images, measured GPU time | Cady | Done: 45% memorized at 4k epochs (`results/linear_2k/`) |
| Memorization metric, sanity checks, initial result/nearest neighbors | Varun | TODO |
| 8+ related papers, experiment hypotheses, skeleton tables/figures | Team | TODO |
| Per-member human work, AI assistance/verification, compute costs and credit thought experiment | Team | TODO |

The midway report needs **actual baseline results**, not just a proposal. Be explicit about incomplete experiments and limitations. Report hardware type, GPU-hours, measured runtimes, and dollar-equivalent compute. **Check the course materials/TA for the cloud-credit thought-experiment amount**, since the project specification and draft rubric differ.

## Next experiments (after the midway baseline)

1. **Cosine DDPM:** Change `beta_schedule` to `"squaredcos_cap_v2"`, retrain a separate U-Net with otherwise matched settings, then compare memorization ratios and sample quality.
2. **Optional intermediate-noise mitigation:** Implement only if the linear/cosine pipeline is stable and the method can be defined precisely.
3. **Downstream synthetic augmentation:** Compare ResNet-18 trained with real data versus real + synthetic data; optionally remove highly memorized synthetic samples. Keep synthetic counts and classifier training budgets matched.

**Do not** treat changing a scheduler only at inference time as equivalent to training with a different noise schedule.

## Working timeline

- **Nov 16:** Agree on data split, subset IDs, model configs, metric definition; start C1 and DDPM smoke test; ask TA about replication.
- **Nov 17:** Run classifier controls and DDPM pilot; test memorization evaluator.
- **Nov 18:** Collect preliminary checkpoint samples, metrics and plots; evaluate replication feasibility.
- **Nov 19:** Freeze results where possible; write methods, results, compute and limitations.
- **Nov 20:** Validate claims/figures, document incomplete items, submit midway report.

## Experiment logging (everyone)

For every run, record: **run ID, owner, Git commit, dataset/version/split/subset IDs, preprocessing, model and package versions, hyperparameters, seed, GPU model/VRAM, elapsed GPU time, checkpoint, evaluation metric and sample count, result, and any AI-assisted work plus how it was verified.**

Suggested repo folders (optional): `classification/`, `diffusion/`, `memorization/`, `configs/`, `results/`, `reports/`.
