# Evaluating DDPM Memorization and Classification Performance Through Noise Modifications on DermaMNIST-C

**Cady He** (cadyh@andrew.cmu.edu), **Nandini Agarwal** (nagarwa2@andrew.cmu.edu), **Varun Chandra** (vchandr2@andrew.cmu.edu)

10-623 Generative AI Final Project, Carnegie Mellon University

## Introduction

Class-conditional DDPMs can augment medical image datasets, which often suffer from class
imbalances, to improve classification performance. However, diffusion models memorize, where
generated images closely resemble specific training images instead of creating novel images
[Gu et al., 2023]. We explore the following questions: (RQ1) How do variations in noise
schedules during DDPM training and noise variance at inference affect memorization on
DermaMNIST-C? (RQ2) How do synthetic images with varying memorization levels impact the
downstream classification performance in DermaMNIST-C? We train DDPMs with various noise
configurations, evaluate the memorization ratio, and then train ResNet-18 classifiers with
augmented images generated from these DDPMs to evaluate AUC/ACC/F1-scores. Our contribution is
a novel application of existing methods to a new setting. We found that taking less steps in
the intermediate noise levels during DDPM training helps lower memorization, from 90.1% of
samples with the linear schedule to 22.4% when that band gets 10% of its original steps.
Higher noise variance at inference helps reduce the effect of memorization, with the best
configuration achieving 5.3% memorization ratio. Different methods improve different
per-class/overall metrics in downstream classification evals, and our methods mostly improve
on linear synthetic augmentation.

## Repository structure

★ marks the files that contain human written code corresponding to the code review

```
.
├── diffusion/                 DDPM training and sampling (diffusers UNet2DModel + DDPMScheduler)
│   ├── common.py            ★ custom beta schedules (compress) and γ-scaled inference noise
│   ├── train.py               
│   ├── sample.py             
│   └── make_subset.py         
├── memorization/              memorization evaluation
│   ├── danger_zone.py       ★ custom noise band (posterior concentration + shell coverage)
│   ├── shift_invariant.py   ★ shift- and flip-invariant memorization metric
│   └── ratio.py, ...          
├── classification_nand/       ResNet-18 downstream classification (run in Colab)
│   ├── notebooks/
│   │   └── comp_gamma_8k_loop.ipynb  ★ full-training-set classification loop over synthetic sets
│   ├── log_txt_files/, log_json_files/, log_df_and_stat_parquet_files/   
│   └── README.md
├── img_diversity_nand/        per-class image diversity of generated samples
│   ├── img_diversity_distances.py  ★ nearest-neighbour diversity eval, one PDF page per class
│   └── *_diversity.pdf        
├── edm/                       Gu et al. (2023) EDM code, used for the CIFAR-10 2k replication
├── synthetic_data/            generated images and memorization flags handed to the classifier
│   ├── synthetic_sets/        
│   ├── synthetic_sets_2k/     
│   └── synthetic_sets_minority5/   
├── configs/                   
├── runs/                      
├── results/                   
├── tools/                     
├── docs/                      
└── data/                      
```


## Core Results

### Memorization

![Memorization ratio over training for each noise-schedule change](results/figures/memorization_curves_schedules.png)

*Memorization ratio over training for each noise-schedule change (width-128 DDPM, 2k subset,
700 samples per point).*

<p>
  <img src="results/figures/memorization_curves_gamma_sweep.png" width="44%" alt="Memorization ratio at different inference γ">
  <img src="results/figures/memorization_curves_minority.png" width="54%" alt="Memorization ratio for minority-class DDPMs">
</p>

*Left: memorization ratio of the epoch-4,000 linear model sampled at different γ (700 samples
per point). Right: memorization ratio over training for DDPMs trained only on the five minority
classes (1,885 images, 100 samples per class per point).*

### Classification

**Table 1.** Overall accuracy and AUC on the test set. Oversampling raises classes with fewer
than 1000 images to 1000. Transformations applies random horizontal and vertical flips
(p = 0.5 each) and color jitter (brightness, contrast, and saturation = 0.1; hue = 0.05).

| Method | ACC | AUC |
|---|---|---|
| Abhishek et al. (reported) | 0.825 | 0.946 |
| Replication | 0.835 | 0.945 |
| Oversampling | 0.833 | 0.945 |
| Transformations | 0.845 | 0.955 |

**Table 2.** Per-class F1 scores for each baseline run.

| Class | Replication | Oversamp. | Transform. |
|---|---|---|---|
| AKIEC | 0.320 | 0.282 | 0.467 |
| BCC | 0.478 | 0.494 | 0.549 |
| BKL | 0.381 | 0.440 | 0.513 |
| DF | 0.625 | 0.500 | 0.000 |
| MEL | 0.474 | 0.424 | 0.491 |
| NV | 0.936 | 0.937 | 0.942 |
| VASC | 0.647 | 0.848 | 0.692 |
| Macro avg | 0.552 | 0.561 | 0.522 |
| Weighted avg | 0.822 | 0.827 | 0.842 |

**Tables 3 and 4.** Mean ± standard deviation (3 runs) of F1 scores, accuracy, and AUC on the
full training set with synthetic augmentation under different DDPM configurations (AKIEC, BCC,
BKL, DF and VASC are augmented to 1,000 images each). M. indicates the minority-class subset
config.

| Metric | Linear | Cosine | Gap | Sigmoid | Comp. 0.1 DZ | Comp. 0.1 DZ (γ = 2) |
|---|---|---|---|---|---|---|
| AKIEC | 0.416 ± 0.022 | 0.342 ± 0.110 | 0.276 ± 0.031 | 0.401 ± 0.059 | 0.387 ± 0.089 | 0.425 ± 0.070 |
| BCC | 0.469 ± 0.027 | 0.443 ± 0.054 | 0.432 ± 0.093 | 0.415 ± 0.033 | 0.417 ± 0.011 | 0.329 ± 0.068 |
| BKL | 0.460 ± 0.035 | 0.417 ± 0.052 | 0.441 ± 0.044 | 0.447 ± 0.073 | 0.437 ± 0.066 | 0.471 ± 0.046 |
| DF | 0.338 ± 0.159 | 0.307 ± 0.313 | 0.231 ± 0.099 | 0.364 ± 0.128 | 0.275 ± 0.088 | 0.243 ± 0.091 |
| MEL | 0.343 ± 0.064 | 0.349 ± 0.150 | 0.381 ± 0.075 | 0.400 ± 0.132 | 0.393 ± 0.136 | 0.469 ± 0.069 |
| NV | 0.934 ± 0.004 | 0.929 ± 0.013 | 0.930 ± 0.006 | 0.934 ± 0.008 | 0.933 ± 0.007 | 0.937 ± 0.003 |
| VASC | 0.743 ± 0.018 | 0.671 ± 0.230 | 0.703 ± 0.033 | 0.763 ± 0.099 | 0.648 ± 0.151 | 0.598 ± 0.056 |
| Macro avg (F1) | 0.529 ± 0.035 | 0.494 ± 0.106 | 0.485 ± 0.028 | 0.532 ± 0.052 | 0.498 ± 0.045 | 0.496 ± 0.019 |
| Weighted avg (F1) | 0.822 ± 0.010 | 0.810 ± 0.027 | 0.812 ± 0.009 | 0.822 ± 0.017 | 0.817 ± 0.013 | 0.825 ± 0.004 |
| Accuracy (ACC) | 0.836 ± 0.003 | 0.823 ± 0.028 | 0.823 ± 0.005 | 0.830 ± 0.012 | 0.823 ± 0.017 | 0.828 ± 0.009 |
| AUC | 0.940 ± 0.008 | 0.931 ± 0.027 | 0.941 ± 0.013 | 0.943 ± 0.009 | 0.941 ± 0.001 | 0.941 ± 0.005 |

| Metric | Lin. (γ = 2) | M. Lin. (γ = 1) | M. Lin. (γ = 2) | M. Dod. 0.1 (γ = 1) | M. Dod. 0.1 (γ = 2) |
|---|---|---|---|---|---|
| AKIEC | 0.426 ± 0.026 | 0.478 ± 0.087 | 0.405 ± 0.150 | 0.364 ± 0.072 | 0.434 ± 0.033 |
| BCC | 0.452 ± 0.046 | 0.401 ± 0.057 | 0.402 ± 0.040 | 0.394 ± 0.061 | 0.387 ± 0.027 |
| BKL | 0.517 ± 0.044 | 0.437 ± 0.099 | 0.377 ± 0.143 | 0.479 ± 0.033 | 0.520 ± 0.003 |
| DF | 0.329 ± 0.134 | 0.332 ± 0.148 | 0.323 ± 0.083 | 0.297 ± 0.259 | 0.255 ± 0.086 |
| MEL | 0.358 ± 0.092 | 0.319 ± 0.118 | 0.441 ± 0.067 | 0.461 ± 0.069 | 0.489 ± 0.022 |
| NV | 0.937 ± 0.001 | 0.927 ± 0.004 | 0.924 ± 0.008 | 0.935 ± 0.004 | 0.936 ± 0.002 |
| VASC | 0.747 ± 0.101 | 0.711 ± 0.192 | 0.781 ± 0.070 | 0.790 ± 0.072 | 0.707 ± 0.080 |
| Macro avg (F1) | 0.538 ± 0.010 | 0.515 ± 0.048 | 0.522 ± 0.062 | 0.532 ± 0.036 | 0.532 ± 0.024 |
| Weighted avg (F1) | 0.830 ± 0.002 | 0.812 ± 0.011 | 0.811 ± 0.025 | 0.827 ± 0.007 | 0.833 ± 0.004 |
| Accuracy (ACC) | 0.841 ± 0.004 | 0.827 ± 0.009 | 0.818 ± 0.006 | 0.833 ± 0.008 | 0.833 ± 0.003 |
| AUC | 0.944 ± 0.000 | 0.945 ± 0.003 | 0.946 ± 0.002 | 0.948 ± 0.006 | 0.945 ± 0.006 |

## Main Resources

| Resource | Link |
|---|---|
| Dataset | [DermaMNIST-C (Zenodo)](https://zenodo.org/records/12739457), the corrected release of DermaMNIST |
| Corrected-dataset paper and classifier code | [Abhishek et al., 2025](https://www.nature.com/articles/s41597-025-04382-5) · [Corrected-Skin-Image-Datasets](https://github.com/kakumarabhishek/Corrected-Skin-Image-Datasets) |
| MedMNIST | [medmnist.com](https://medmnist.com/) · [GitHub](https://github.com/MedMNIST/MedMNIST) |
| DDPM | [Ho et al., *Denoising Diffusion Probabilistic Models*](https://arxiv.org/abs/2006.11239) |
| Memorization in diffusion models | [Gu et al., *On Memorization in Diffusion Models*](https://arxiv.org/abs/2310.02664) · [DiffMemorize code](https://github.com/sail-sg/DiffMemorize) |
| Intermediate-noise memorization (danger zone) | [Dodson et al., *Two Calm Ends and the Wild Middle*](https://arxiv.org/abs/2602.17846) |
| Cosine schedule | [Nichol & Dhariwal, *Improved DDPMs*](https://arxiv.org/abs/2102.09672) |
| DDPM implementation | [diffusers `UNet2DModel`](https://huggingface.co/docs/diffusers/api/models/unet2d) · [diffusers `DDPMScheduler`](https://huggingface.co/docs/diffusers/api/schedulers/ddpm) |
