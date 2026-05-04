# Experiment 2 — Augmentation Strategy Comparison
**Author:** Mohamed Hamou (Nadir)  
**Hardware:** RTX 3060 Mobile 6GB | Ubuntu 22.04 | PyTorch 2.4.1+cu121  

## Research Question
Does adaptive augmentation (ADA) outperform no augmentation and fixed augmentation on AFHQ Cat (~5k images)? Does the behaviour generalise to MetFaces (1,336 images)?

## Runs Summary

| Run | Dataset | Aug mode | kimg | Best FID |
|-----|---------|----------|------|----------|
| 1 | AFHQ Cat | noaug | 1000 | **3.91** @ 800 kimg |
| 2 | AFHQ Cat | fixed p=0.4 | 1000 | 64.58 @ 800 → collapse 222.83 @ 1000 |
| 3 | AFHQ Cat | ADA | 500 | **28.40** @ 400 kimg |
| 4 | MetFaces | ADA | 300 | **29.44** @ 300 kimg |

## PyTorch 2.x Patches Applied
1. Disabled version assertions in `conv2d_gradfix.py` and `grid_sample_gradfix.py`
2. Replaced custom `grid_sample` backward with `torch.nn.functional.grid_sample`
3. Set `grid_sample_gradfix.enabled = False` in `training_loop.py`
4. Set `create_graph=False` and `pl_weight=0` in `loss.py`

## Original Finding
Dataset-source proximity controls ADA's p more than dataset size:
- AFHQ Cat (5,153 img, cats, distant from FFHQ) → p = 1.717 ⚠ above safety limit
- MetFaces (1,336 img, portraits, close to FFHQ) → p = 0.427 ✓ within safe range

## Files
