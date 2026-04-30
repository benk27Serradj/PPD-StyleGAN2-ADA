#!/bin/bash
# Compute FID and KID for all 4 runs, all 6 snapshots each
# Total: 24 metric computations, estimated ~8-12 hours

cd /home/benk/Desktop/ppd/stylegan2-ada-pytorch
source venv/bin/activate

# Log everything to file AND terminal
exec > >(tee -a metrics_log.txt) 2>&1
DATA=/home/benk/datasets/afhqcat256.zip
METRICS=fid50k_full,kid50k_full

echo "=========================================="
echo "Starting metric computation: $(date)"
echo "=========================================="

for augpipe in blit bg bgc bgcfnc; do
    RUNDIR=$(ls -d ./runs/task1_${augpipe}/00000-*)
    echo ""
    echo "=========================================="
    echo "Processing: $augpipe"
    echo "Run dir: $RUNDIR"
    echo "=========================================="

    for snap in 000000 000100 000200 000300 000400 000500; do
        PKL="${RUNDIR}/network-snapshot-${snap}.pkl"
        if [ -f "$PKL" ]; then
            echo ""
            echo "[$(date)] Computing metrics for ${augpipe} snapshot ${snap}..."
            python calc_metrics.py --metrics=$METRICS --data=$DATA --network=$PKL
            echo "[$(date)] Done: ${augpipe} snapshot ${snap}"
        else
            echo "WARNING: $PKL not found, skipping"
        fi
    done
done

echo ""
echo "=========================================="
echo "All metrics computed: $(date)"
echo "=========================================="
