#!/bin/bash
# Task 1b: Augmentation pipeline ablation on Flowers-2k (2,000 images from Oxford Flowers 102)
# Same settings as Task 1 on AFHQ Cat, just a different dataset.
# Total estimated time: ~30 hours (4 runs x ~7.5 h each on RTX 3070 Laptop 8GB).

cd /home/benk/Desktop/ppd/stylegan2-ada-pytorch
source venv/bin/activate

exec > >(tee -a task1b_train_log.txt) 2>&1

DATA=/home/benk/datasets/flowers2k256.zip
RESUME=ffhq256
COMMON="--data=$DATA --gpus=1 --cfg=auto --aug=ada --resume=$RESUME --mirror=1 --snap=25 --kimg=500 --metrics=none --nobench=1"

echo "=========================================="
echo "Task 1b — Flowers-2k augpipe ablation"
echo "Start: $(date)"
echo "=========================================="

for augpipe in blit bg bgc bgcfnc; do
    OUTDIR=./runs/task1b_${augpipe}
    mkdir -p "$OUTDIR"
    echo ""
    echo "=========================================="
    echo "[$(date)] Starting run: $augpipe"
    echo "=========================================="
    python train.py --outdir=$OUTDIR --augpipe=$augpipe $COMMON
    echo "[$(date)] Finished: $augpipe"
done

echo ""
echo "=========================================="
echo "All Task 1b runs complete: $(date)"
echo "=========================================="
