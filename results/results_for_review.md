# Results — Augmentation Pipeline Ablation (for report verification)

## Experimental setup (identical across both experiments)

- Framework: official StyleGAN2-ADA PyTorch implementation
- Config: `auto` (256×256 → lighter arch; channel base 16,384 i.e. 0.5× feature maps vs config F, 2-layer mapping network)
- Resume from pre-trained FFHQ-256 checkpoint (`ffhq-res256-mirror-paper256-noaug.pkl`)
- ADA enabled, target $r_t = 0.6$, `ada_kimg = 100`
- Batch size 16, FP16 on top 4 resolution layers
- Adam: lr = 0.0025, betas = (0, 0.99)
- R1 regularization: gamma = 0.8192
- Dataset x-flip enabled
- Each run: 500 kimg (~7.5 h on RTX 3070 Laptop 8 GB)
- FID and KID computed post-training with `calc_metrics.py` (fid50k_full, kid50k_full)
- Seed = 0 for all runs

## Datasets

- **AFHQ Cat** — 5,153 images at 256×256 (AFHQ Cat train split)
- **Flowers-2k** — 2,000 images at 256×256, randomly sampled (seed=0) from Oxford Flowers 102 (8,189 total images, 102 classes). Prepared with `dataset_tool.py` using `--resize-filter=box`.

## Augmentation pipelines tested (strict supersets)

| Pipeline | Transforms |
|---|---|
| Blit   | x-flip, 90° rotation, integer translation |
| BG     | Blit + scaling, rotation, anisotropy, fractional translation |
| BGC    | BG + brightness, contrast, luma flip, hue, saturation |
| BGCFNC | BGC + image-space filtering, additive noise, cutout |

---

## Experiment 1 — AFHQ Cat (5,153 images)

### Final metrics at 500 kimg

| Pipeline | FID    | KID×10³ | Final p |
|----------|-------:|--------:|--------:|
| Blit     | 4.251  | 1.184   | 0.744   |
| BG       | 4.129  | 1.044   | 0.339   |
| BGC      | 4.058  | 1.063   | 0.211   |
| BGCFNC   | 3.871  | 0.921   | 0.156   |

### FID at each snapshot

| Pipeline | 0 kimg  | 100    | 200   | 300   | 400   | 500   |
|----------|--------:|-------:|------:|------:|------:|------:|
| Blit     | 228.74  | 6.43   | 4.99  | 4.52  | 4.32  | 4.25  |
| BG       | 228.66  | 5.96   | 5.11  | 4.71  | 4.73  | 4.13  |
| BGC      | 228.83  | 6.94   | 5.56  | 4.86  | 4.61  | 4.06  |
| BGCFNC   | 228.66  | 6.32   | 5.51  | 4.50  | 4.57  | 3.87  |

### KID×10³ at each snapshot

| Pipeline | 0 kimg   | 100   | 200   | 300   | 400   | 500   |
|----------|---------:|------:|------:|------:|------:|------:|
| Blit     | 258.368  | 1.956 | 1.494 | 1.181 | 1.158 | 1.184 |
| BG       | 257.909  | 1.621 | 1.472 | 1.181 | 1.342 | 1.044 |
| BGC      | 258.285  | 2.040 | 1.689 | 1.387 | 1.427 | 1.063 |
| BGCFNC   | 258.432  | 1.702 | 1.775 | 1.089 | 1.677 | 0.921 |

### Augmentation probability p at each snapshot (nearest-kimg from stats.jsonl)

| Pipeline | 0 kimg | 100   | 200   | 300   | 400   | 500   |
|----------|-------:|------:|------:|------:|------:|------:|
| Blit     | 0.000  | 0.486 | 0.624 | 0.689 | 0.701 | 0.744 |
| BG       | 0.000  | 0.273 | 0.310 | 0.307 | 0.335 | 0.339 |
| BGC      | 0.000  | 0.188 | 0.196 | 0.189 | 0.201 | 0.211 |
| BGCFNC   | 0.000  | 0.142 | 0.138 | 0.133 | 0.152 | 0.156 |

Note: kimg=0 FID/KID reflect the pre-trained FFHQ checkpoint (domain mismatch with cats).

---

## Experiment 2 — Flowers-2k (2,000 images, random subset of Oxford Flowers 102)

### Final metrics at 500 kimg

| Pipeline | FID     | KID×10³ | Final p |
|----------|--------:|--------:|--------:|
| Blit     | 18.084  | 3.981   | 3.737   |
| BG       | 24.784  | 8.655   | 2.364   |
| BGC      | 16.831  | 3.139   | 0.502   |
| BGCFNC   | 16.417  | 3.428   | 0.319   |

### FID at each snapshot

| Pipeline | 0 kimg  | 100    | 200    | 300    | 400    | 500    |
|----------|--------:|-------:|-------:|-------:|-------:|-------:|
| Blit     | 269.44  | 22.83  | 19.22  | 17.78  | 17.85  | 18.08  |
| BG       | 269.58  | 24.39  | 27.78  | 28.46  | 28.25  | 24.78  |
| BGC      | 269.60  | 21.29  | 19.50  | 17.36  | 16.88  | 16.83  |
| BGCFNC   | 269.35  | 22.06  | 19.07  | 17.71  | 17.03  | 16.42  |

### KID×10³ at each snapshot

| Pipeline | 0 kimg   | 100    | 200    | 300    | 400    | 500   |
|----------|---------:|-------:|-------:|-------:|-------:|------:|
| Blit     | 285.353  | 8.980  | 5.287  | 4.179  | 3.948  | 3.981 |
| BG       | 285.072  | 9.257  | 11.196 | 11.911 | 12.575 | 8.655 |
| BGC      | 284.266  | 6.987  | 5.510  | 4.669  | 3.543  | 3.139 |
| BGCFNC   | 285.350  | 7.987  | 5.696  | 4.843  | 4.167  | 3.428 |

### Augmentation probability p at each snapshot (nearest-kimg from stats.jsonl)

| Pipeline | 0 kimg | 100   | 200   | 300   | 400   | 500   |
|----------|-------:|------:|------:|------:|------:|------:|
| Blit     | 0.000  | 0.709 | 1.372 | 2.116 | 2.909 | 3.737 |
| BG       | 0.000  | 0.593 | 0.932 | 1.283 | 1.765 | 2.364 |
| BGC      | 0.000  | 0.328 | 0.394 | 0.416 | 0.450 | 0.502 |
| BGCFNC   | 0.000  | 0.223 | 0.262 | 0.297 | 0.309 | 0.319 |

Note: no clamping on p in the implementation — Blit and BG grow unboundedly past the paper's safety limit of ~0.8. The directory layout for Flowers-2k runs is unusual: bgc and bgcfnc were saved under `task1b_bg/00001-*` and `task1b_bg/00002-*` respectively (same `--outdir` was reused; each augpipe still has its own isolated subfolder with its own stats and snapshots). Does not affect any numbers.

---

## Key observations (verify against paper)

1. **AFHQ Cat** — all pipelines perform similarly (FID spread 4.25 − 3.87 = 0.38). BGCFNC best, Blit worst. All p values stay below 0.8.
2. **Flowers-2k** — FID spread is 24.78 − 16.42 = 8.37 (≈22× AFHQ Cat). BGCFNC best, BG (not Blit) worst. BG's FID actually degrades between 100 kimg and 400 kimg.
3. **p saturation on Flowers-2k** — Blit reaches p=3.737 and BG reaches p=2.364. Both far above paper's safety limit of ~0.8 (Section 2.2, Figure 3). ADA does not clamp. BGC and BGCFNC stay in safe range.
4. **BGCFNC > BGC on both datasets** — 3.87 vs 4.06 on AFHQ Cat, 16.42 vs 16.83 on Flowers-2k. Small but consistent in direction.
5. **AFHQ Cat ordering at 100 kimg** — BG is fastest (FID 5.96), followed by Blit (6.43), BGCFNC (6.32), BGC (6.94). Then Blit leads at 200-400 kimg, BGCFNC overtakes at 500 kimg.
