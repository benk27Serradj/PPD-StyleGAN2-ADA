#!/bin/bash
# ============================================================
# NADIR — All commands used for Experiment 2
# PPD Project — StyleGAN2-ADA
# Hardware: RTX 3060 Mobile 6GB | Ubuntu 22.04 | PyTorch 2.4.1
# ============================================================

# ── ENVIRONMENT SETUP ──
conda create -n stylegan2 python=3.8 -y
conda activate stylegan2
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install click requests tqdm pyspng ninja imageio-ffmpeg==0.4.3 scipy pillow psutil
sudo apt install screen -y

# ── REPO ──
git clone https://github.com/NVlabs/stylegan2-ada-pytorch.git
git clone https://github.com/benk27Serradj/PPD-StyleGAN2-ADA.git
cd PPD-StyleGAN2-ADA && git checkout -b nadir && cd ..

# ── PYTORCH 2.x PATCHES ──
# 1. Disable version assertions
sed -i 's/assert _version in/# assert _version in/' stylegan2-ada-pytorch/torch_utils/ops/conv2d_gradfix.py
sed -i 's/assert _version in/# assert _version in/' stylegan2-ada-pytorch/torch_utils/ops/grid_sample_gradfix.py

# 2. Replace grid_sample_gradfix.py entirely
cat > stylegan2-ada-pytorch/torch_utils/ops/grid_sample_gradfix.py << 'PYEOF'
import torch
enabled = False
def grid_sample(input, grid, mode='bilinear', padding_mode='zeros', align_corners=False):
    return torch.nn.functional.grid_sample(input=input, grid=grid, mode=mode, padding_mode=padding_mode, align_corners=align_corners)
PYEOF

# 3. Disable grid_sample in training_loop.py
sed -i 's/grid_sample_gradfix.enabled = True/grid_sample_gradfix.enabled = False/' stylegan2-ada-pytorch/training/training_loop.py

# 4. Replace grid_sample call in augment.py
sed -i 's/images = grid_sample_gradfix.grid_sample(images, grid)/images = torch.nn.functional.grid_sample(images, grid, mode="bilinear", padding_mode="zeros", align_corners=False)/' stylegan2-ada-pytorch/training/augment.py

# 5. Fix loss.py (create_graph + pl_weight)
sed -i 's/create_graph=True, only_inputs=False/create_graph=False, only_inputs=True/' stylegan2-ada-pytorch/training/loss.py
sed -i 's/pl_weight=2)/pl_weight=0)/' stylegan2-ada-pytorch/training/loss.py

# ── DATASET PREPARATION ──
# Download AFHQ Cat from Kaggle: https://www.kaggle.com/datasets/andrewmvd/animal-faces
# Extract to: ~/PPD_Project/datasets/afhq/afhq/train/cat/
python stylegan2-ada-pytorch/dataset_tool.py \
    --source=/home/hamoumohamednadir/PPD_Project/datasets/afhq/afhq/train/cat \
    --dest=/home/hamoumohamednadir/PPD_Project/datasets/afhqcat256.zip \
    --width=256 --height=256

# Download MetFaces from Kaggle → extract to ~/PPD_Project/datasets/metfaces_images/
python stylegan2-ada-pytorch/dataset_tool.py \
    --source=/home/hamoumohamednadir/PPD_Project/datasets/metfaces_images \
    --dest=/home/hamoumohamednadir/PPD_Project/datasets/metfaces256.zip \
    --width=256 --height=256

# ── VALIDATION TEST ──
python stylegan2-ada-pytorch/generate.py --outdir=test_output --trunc=0.7 --seeds=0-5 \
    --network=https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/metfaces.pkl

# ── RUN 1 — No Augmentation (baseline) ──
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -W ignore stylegan2-ada-pytorch/train.py \
    --outdir=/home/hamoumohamednadir/PPD_Project/runs/task2_noaug \
    --data=/home/hamoumohamednadir/PPD_Project/datasets/afhqcat256.zip \
    --gpus=1 --cfg=auto \
    --aug=noaug \
    --resume=ffhq256 \
    --mirror=1 --snap=200 --metrics=fid50k_full \
    --batch=16 --kimg=1000

# ── RUN 2 — Fixed Augmentation p=0.4 ──
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -W ignore stylegan2-ada-pytorch/train.py \
    --outdir=/home/hamoumohamednadir/PPD_Project/runs/task2_fixed04 \
    --data=/home/hamoumohamednadir/PPD_Project/datasets/afhqcat256.zip \
    --gpus=1 --cfg=auto \
    --aug=fixed --p=0.4 \
    --resume=ffhq256 \
    --mirror=1 --snap=200 --metrics=fid50k_full \
    --batch=16 --kimg=1000

# ── RUN 3 — ADA (adaptive augmentation) ──
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -W ignore stylegan2-ada-pytorch/train.py \
    --outdir=/home/hamoumohamednadir/PPD_Project/runs/task2_ada \
    --data=/home/hamoumohamednadir/PPD_Project/datasets/afhqcat256.zip \
    --gpus=1 --cfg=auto \
    --aug=ada \
    --resume=ffhq256 \
    --mirror=1 --snap=200 --metrics=fid50k_full \
    --batch=16 --kimg=500

# ── RUN 4 — ADA on MetFaces (generalisation) ──
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -W ignore stylegan2-ada-pytorch/train.py \
    --outdir=/home/hamoumohamednadir/PPD_Project/runs/metfaces_ada \
    --data=/home/hamoumohamednadir/PPD_Project/datasets/metfaces256.zip \
    --gpus=1 --cfg=auto \
    --aug=ada \
    --resume=ffhq256 \
    --mirror=1 --snap=100 --metrics=fid50k_full \
    --batch=16 --kimg=300

# ── GENERATE IMAGES FROM BEST SNAPSHOTS ──
# Run 1 - noaug (best snapshot = 000600)
python -W ignore stylegan2-ada-pytorch/generate.py \
    --outdir=/home/hamoumohamednadir/PPD_Project/results/images_noaug \
    --trunc=0.7 --seeds=0-24 \
    --network=/home/hamoumohamednadir/PPD_Project/runs/task2_noaug/00001-afhqcat256-mirror-auto1-batch16-noaug-resumeffhq256/network-snapshot-000600.pkl

# Run 2 - fixed (best snapshot = 000800)
python -W ignore stylegan2-ada-pytorch/generate.py \
    --outdir=/home/hamoumohamednadir/PPD_Project/results/images_fixed \
    --trunc=0.7 --seeds=0-24 \
    --network=/home/hamoumohamednadir/PPD_Project/runs/task2_fixed04/00021-afhqcat256-mirror-auto1-kimg1000-batch16-fixed-p0.4-resumeffhq256/network-snapshot-000800.pkl

# Run 3 - ADA (best snapshot = 000400)
python -W ignore stylegan2-ada-pytorch/generate.py \
    --outdir=/home/hamoumohamednadir/PPD_Project/results/images_ada \
    --trunc=0.7 --seeds=0-24 \
    --network=/home/hamoumohamednadir/PPD_Project/runs/task2_ada/00000-afhqcat256-mirror-auto1-kimg500-batch16-ada-resumeffhq256/network-snapshot-000400.pkl

# Run 4 - MetFaces ADA
python -W ignore stylegan2-ada-pytorch/generate.py \
    --outdir=/home/hamoumohamednadir/PPD_Project/results/images_metfaces \
    --trunc=0.7 --seeds=0-24 \
    --network=/home/hamoumohamednadir/PPD_Project/runs/metfaces_ada/00001-metfaces256-mirror-auto1-kimg300-batch16-ada-resumeffhq256/network-snapshot-000300.pkl

# ── COMPUTE FID METRICS ──
python stylegan2-ada-pytorch/calc_metrics.py --metrics=fid50k_full \
    --data=/home/hamoumohamednadir/PPD_Project/datasets/afhqcat256.zip \
    --network=/home/hamoumohamednadir/PPD_Project/runs/task2_noaug/00001-afhqcat256-mirror-auto1-batch16-noaug-resumeffhq256/network-snapshot-000600.pkl

# ── EXTRACT STATS ──
python code/extract_stats.py
