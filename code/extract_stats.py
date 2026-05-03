"""
Extract FID scores and augmentation p values from training logs.
Nadir — Experiment 2 — PPD StyleGAN2-ADA
"""
import json, os, glob

BASE = '/home/hamoumohamednadir/PPD_Project/runs'

runs = {
    'noaug':   glob.glob(f'{BASE}/task2_noaug/*/metric-fid50k_full.jsonl'),
    'fixed04': glob.glob(f'{BASE}/task2_fixed04/*/metric-fid50k_full.jsonl'),
    'ada':     glob.glob(f'{BASE}/task2_ada/*/metric-fid50k_full.jsonl'),
    'metfaces':glob.glob(f'{BASE}/metfaces_ada/*/metric-fid50k_full.jsonl'),
}

print("=" * 60)
print("FID RESULTS — Experiment 2 (Nadir)")
print("=" * 60)

for run_name, files in runs.items():
    print(f"\n── {run_name.upper()} ──")
    for f in sorted(files):
        with open(f) as fp:
            for line in fp:
                d = json.loads(line)
                fid = d['results']['fid50k_full']
                pkl = d['snapshot_pkl']
                kimg = int(''.join(filter(str.isdigit, pkl.split('snapshot-')[1].split('.')[0])))
                print(f"  kimg {kimg:4d} | FID = {fid:.4f}")

print("\n" + "=" * 60)
print("p EVOLUTION — ADA runs")
print("=" * 60)

for run_name in ['ada', 'metfaces']:
    log_files = glob.glob(f'{BASE}/task2_{run_name}/*/log.txt') + \
                glob.glob(f'{BASE}/{run_name}_ada/*/log.txt')
    for log_file in sorted(log_files):
        print(f"\n── {run_name.upper()} ({os.path.dirname(log_file).split('/')[-1]}) ──")
        with open(log_file) as f:
            for line in f:
                if 'augment' in line and 'tick' in line:
                    parts = line.strip().split()
                    tick_idx = parts.index('tick') + 1 if 'tick' in parts else -1
                    aug_idx  = parts.index('augment') + 1 if 'augment' in parts else -1
                    kimg_idx = parts.index('kimg') + 1 if 'kimg' in parts else -1
                    if tick_idx > 0 and aug_idx > 0:
                        tick = parts[tick_idx]
                        kimg = parts[kimg_idx] if kimg_idx > 0 else '?'
                        p_val = parts[aug_idx]
                        if int(tick) % 10 == 0:
                            print(f"  tick {tick:4s} | kimg {kimg:7s} | p = {p_val}")
