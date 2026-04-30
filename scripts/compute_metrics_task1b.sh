#!/bin/bash
# Compute FID and KID for all Task 1b runs, all snapshots.
# Total: 24 metric computations, ~8-12 hours.

cd /home/benk/Desktop/ppd/stylegan2-ada-pytorch
source venv/bin/activate

exec > >(tee -a metrics_log_task1b.txt) 2>&1

DATA=/home/benk/datasets/flowers2k256.zip
METRICS=fid50k_full,kid50k_full

echo "=========================================="
echo "Task 1b metrics: $(date)"
echo "=========================================="

declare -A RUN_DIRS
RUN_DIRS[blit]="./runs/task1b_blit/00000-flowers2k256-mirror-auto1-kimg500-ada-blit-resumeffhq256"
RUN_DIRS[bg]="./runs/task1b_bg/00000-flowers2k256-mirror-auto1-kimg500-ada-bg-resumeffhq256"
RUN_DIRS[bgc]="./runs/task1b_bg/00001-flowers2k256-mirror-auto1-kimg500-ada-bgc-resumeffhq256"
RUN_DIRS[bgcfnc]="./runs/task1b_bg/00002-flowers2k256-mirror-auto1-kimg500-ada-bgcfnc-resumeffhq256"

for augpipe in blit bg bgc bgcfnc; do
    RUNDIR="${RUN_DIRS[$augpipe]}"
    if [ ! -d "$RUNDIR" ]; then
        echo "WARNING: run dir not found: $RUNDIR"
        continue
    fi
    echo ""
    echo "=========================================="
    echo "Processing: $augpipe"
    echo "Run dir: $RUNDIR"
    echo "=========================================="

    for snap in 000000 000100 000200 000300 000400 000500; do
        PKL="${RUNDIR}/network-snapshot-${snap}.pkl"
        if [ -f "$PKL" ]; then
            echo ""
            echo "[$(date)] Computing metrics: ${augpipe} snapshot ${snap}"
            python calc_metrics.py --metrics=$METRICS --data=$DATA --network=$PKL
            echo "[$(date)] Done: ${augpipe} ${snap}"
        else
            echo "WARNING: $PKL not found"
        fi
    done
done

echo ""
echo "=========================================="
echo "Task 1b metrics complete: $(date)"
echo "=========================================="
