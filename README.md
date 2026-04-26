# PPD — Training Generative Adversarial Networks with Limited Data

**Projet de Programmation Pour la Data-Science (PPD)**
Master 1 — Machine Learning pour la Science des Données (MLSD)
Université Paris Cité — 2025–2026

## Paper

T. Karras, M. Aittala, J. Hellsten, S. Laine, J. Lehtinen, and T. Aila.
*Training Generative Adversarial Networks with Limited Data.* NeurIPS 2020.
[arXiv:2006.06676](https://arxiv.org/abs/2006.06676)

Official codebase: [NVlabs/stylegan2-ada-pytorch](https://github.com/NVlabs/stylegan2-ada-pytorch)

## Team

| Member | Branch | Experiment |
|--------|--------|------------|
| BENKHEDDA Mohamed (Serradj) | `serradj` | Augmentation pipeline ablation (AFHQ Cat + Flowers-2k) |
| HAMOU Mohamed (Nadir) | `nadir` | ADA vs no-augmentation vs fixed-p (AFHQ Cat + MetFaces) |
| MANAI Ilyes | `ilyes` | Reproduction of pre-trained checkpoints (CPU) |
| BOUKOUIREN Mohammed Ramadan | `ramadan` | Augmentation visualization + non-leaking analysis |

## Repository Structure

Each team member works on their own branch. No merging into main.

```
main                  ← This README + project overview
├── serradj/          ← Experiment 3: pipeline ablation (blit / bg / bgc / bgcfnc)
├── nadir/            ← Experiment 2: noaug vs fixed p=0.4 vs ADA
├── ilyes/            ← Experiment 1: pre-trained checkpoint reproduction
└── ramadan/          ← Experiment 4: augmentation visualizations
```

## Experiments Summary

### Experiment 1 — Reproduction (Ilyes)
Verify the paper's FID scores by running official pre-trained checkpoints on AFHQ Cat/Dog/Wild, MetFaces, and CIFAR-10. CPU-only setup with code adaptations for float32 inference.

### Experiment 2 — Augmentation Strategy Comparison (Nadir)
Compare three augmentation strategies on AFHQ Cat (5,153 images at 256×256):
- `--aug=noaug` (no augmentation)
- `--aug=fixed --p=0.4` (fixed augmentation)
- `--aug=ada` (adaptive — the paper's method)

Additional ADA run on MetFaces (1,336 images) for cross-dataset generalization.

### Experiment 3 — Pipeline Ablation (Serradj)
Test four augmentation pipeline configurations with ADA on two datasets:
- **AFHQ Cat** (5,153 images at 256×256)
- **Flowers-2k** (2,000 random images from Oxford Flowers 102 at 256×256)

Pipelines: `--augpipe=blit`, `--augpipe=bg`, `--augpipe=bgc`, `--augpipe=bgcfnc`

All runs use transfer learning from FFHQ-256, 500 kimg, batch size 16.

### Experiment 4 — Augmentation Visualization (Ramadan)
Visual and theoretical analysis of the six augmentation categories (blit, geom, color, filter, noise, cutout) at p ∈ {0.2, 0.5, 0.8, 1.0}. Includes non-leaking condition analysis.

## Setup

```bash
# Clone
git clone https://github.com/benk27Serradj/PPD-StyleGAN2-ADA.git
cd PPD-StyleGAN2-ADA

# Switch to a member's branch to see their work
git checkout serradj    # or nadir, ilyes, ramadan

# Environment (example for experiments 2 and 3)
python -m venv venv
source venv/bin/activate
pip install torch torchvision
pip install click requests tqdm pyspng ninja imageio-ffmpeg psutil scipy

# The official StyleGAN2-ADA code is required
git clone https://github.com/NVlabs/stylegan2-ada-pytorch.git
```

## Key Findings

1. **BGC is a safe default but BGCFNC is slightly better** on both AFHQ Cat (FID 3.87 vs 4.06) and Flowers-2k (FID 16.42 vs 16.83).
2. **ADA's p is not clamped in the implementation.** On Flowers-2k with weak pipelines, p grows to 3.74 (Blit) and 2.36 (BG), far above the paper's safety limit of 0.8, causing quality degradation.
3. **Dataset–source proximity matters more than dataset size** for transfer learning behavior.

## Supervisor

Séverine AFFELDT

## License

This project is for academic purposes only. The subject and developments are the property of the university and supervisors.
