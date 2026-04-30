"""
Plot results for Task 1: Augmentation Pipeline Ablation on AFHQ Cat.
Produces figures similar to the paper's Figure 4 (FID vs augmentation categories)
and Figure 5c (p evolution over training).
"""

import json
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'serif'
matplotlib.rcParams['font.size'] = 11

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

runs = {
    'Blit':   'runs/task1_blit',
    'BG':     'runs/task1_bg',
    'BGC':    'runs/task1_bgc',
    'BGCFNC': 'runs/task1_bgcfnc',
}

colors = {
    'Blit':    '#e41a1c',
    'BG':      '#377eb8',
    'BGC':     '#4daf4a',
    'BGCFNC':  '#ff7f00',
}

dataset_path = '/home/benk/datasets/afhqcat256.zip'
output_dir = 'figures'
os.makedirs(output_dir, exist_ok=True)

# --------------------------------------------------------------------------
# Load stats (p evolution, D signs, kimg)
# --------------------------------------------------------------------------

def load_stats(run_dir):
    run_subdir = [d for d in os.listdir(run_dir) if d.startswith('00000-')][0]
    stats_path = os.path.join(run_dir, run_subdir, 'stats.jsonl')
    kimg_list = []
    p_list = []
    rt_list = []
    with open(stats_path, 'r') as f:
        for line in f:
            data = json.loads(line)
            kimg = data['Progress/kimg']['mean']
            p = data['Progress/augment']['mean']
            rt = data['Loss/signs/real']['mean']
            kimg_list.append(kimg)
            p_list.append(p)
            rt_list.append(rt)
    return np.array(kimg_list), np.array(p_list), np.array(rt_list)

# --------------------------------------------------------------------------
# Load metrics (FID and KID from jsonl files)
# --------------------------------------------------------------------------

def load_metrics(run_dir, metric_name):
    run_subdir = [d for d in os.listdir(run_dir) if d.startswith('00000-')][0]
    metric_path = os.path.join(run_dir, run_subdir, f'metric-{metric_name}.jsonl')
    kimg_list = []
    values = []
    with open(metric_path, 'r') as f:
        for line in f:
            data = json.loads(line)
            # Extract kimg from snapshot name: network-snapshot-XXXXXX.pkl
            snap = data['snapshot_pkl']
            kimg = int(snap.replace('network-snapshot-', '').replace('.pkl', ''))
            kimg_list.append(kimg)
            values.append(data['results'][metric_name])
    return np.array(kimg_list), np.array(values)

# --------------------------------------------------------------------------
# Figure 1: FID over training (similar to paper Figure 6a / Figure 4d)
# --------------------------------------------------------------------------

fig, ax = plt.subplots(1, 1, figsize=(6, 4))

for name, run_dir in runs.items():
    kimg, fid = load_metrics(run_dir, 'fid50k_full')
    # Skip kimg=0 (pre-trained baseline, FID ~228)
    mask = kimg > 0
    ax.plot(kimg[mask], fid[mask], 'o-', color=colors[name], label=name, linewidth=2, markersize=5)

ax.set_xlabel('Training progress (kimg)')
ax.set_ylabel('FID')
ax.set_title('FID over training — AFHQ Cat 256×256 (transfer from FFHQ)')
ax.legend(loc='upper right')
ax.grid(True, alpha=0.3)
ax.set_ylim(bottom=2)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'fid_curves.png'), dpi=200)
plt.savefig(os.path.join(output_dir, 'fid_curves.pdf'))
print('Saved: fid_curves.png / .pdf')

# --------------------------------------------------------------------------
# Figure 2: KID over training
# --------------------------------------------------------------------------

fig, ax = plt.subplots(1, 1, figsize=(6, 4))

for name, run_dir in runs.items():
    kimg, kid = load_metrics(run_dir, 'kid50k_full')
    mask = kimg > 0
    ax.plot(kimg[mask], kid[mask] * 1000, 'o-', color=colors[name], label=name, linewidth=2, markersize=5)

ax.set_xlabel('Training progress (kimg)')
ax.set_ylabel('KID ×10³')
ax.set_title('KID over training — AFHQ Cat 256×256 (transfer from FFHQ)')
ax.legend(loc='upper right')
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'kid_curves.png'), dpi=200)
plt.savefig(os.path.join(output_dir, 'kid_curves.pdf'))
print('Saved: kid_curves.png / .pdf')

# --------------------------------------------------------------------------
# Figure 3: Augmentation probability p over training (similar to paper Fig 5c)
# --------------------------------------------------------------------------

fig, ax = plt.subplots(1, 1, figsize=(6, 4))

for name, run_dir in runs.items():
    kimg, p, _ = load_stats(run_dir)
    ax.plot(kimg, p, color=colors[name], label=name, linewidth=1.5, alpha=0.9)

ax.set_xlabel('Training progress (kimg)')
ax.set_ylabel('Augmentation probability $p$')
ax.set_title('Evolution of $p$ over training — AFHQ Cat 256×256')
ax.legend(loc='upper left')
ax.grid(True, alpha=0.3)
ax.set_ylim(0, 1.0)
ax.axhline(y=0.8, color='gray', linestyle='--', alpha=0.4, label='Safety limit')

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'p_evolution.png'), dpi=200)
plt.savefig(os.path.join(output_dir, 'p_evolution.pdf'))
print('Saved: p_evolution.png / .pdf')

# --------------------------------------------------------------------------
# Figure 4: r_t (overfitting heuristic) over training
# --------------------------------------------------------------------------

fig, ax = plt.subplots(1, 1, figsize=(6, 4))

for name, run_dir in runs.items():
    kimg, _, rt = load_stats(run_dir)
    # Smooth r_t with a rolling window for readability
    window = 10
    if len(rt) > window:
        rt_smooth = np.convolve(rt, np.ones(window)/window, mode='valid')
        kimg_smooth = kimg[window-1:]
    else:
        rt_smooth = rt
        kimg_smooth = kimg
    ax.plot(kimg_smooth, rt_smooth, color=colors[name], label=name, linewidth=1.5, alpha=0.9)

ax.axhline(y=0.6, color='black', linestyle='--', alpha=0.5, linewidth=1)
ax.text(10, 0.62, '$r_t$ target = 0.6', fontsize=9, alpha=0.7)
ax.set_xlabel('Training progress (kimg)')
ax.set_ylabel('$r_t = \\mathbb{E}[\\mathrm{sign}(D_{\\mathrm{train}})]$')
ax.set_title('Overfitting heuristic $r_t$ over training — AFHQ Cat 256×256')
ax.legend(loc='upper right')
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'rt_evolution.png'), dpi=200)
plt.savefig(os.path.join(output_dir, 'rt_evolution.pdf'))
print('Saved: rt_evolution.png / .pdf')

# --------------------------------------------------------------------------
# Figure 5: Combined 2x2 panel (paper-style compact figure)
# --------------------------------------------------------------------------

fig, axes = plt.subplots(2, 2, figsize=(10, 8))

# (a) FID over training
ax = axes[0, 0]
for name, run_dir in runs.items():
    kimg, fid = load_metrics(run_dir, 'fid50k_full')
    mask = kimg > 0
    ax.plot(kimg[mask], fid[mask], 'o-', color=colors[name], label=name, linewidth=2, markersize=4)
ax.set_xlabel('Training progress (kimg)')
ax.set_ylabel('FID')
ax.set_title('(a) FID over training')
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)
ax.set_ylim(bottom=2)

# (b) KID over training
ax = axes[0, 1]
for name, run_dir in runs.items():
    kimg, kid = load_metrics(run_dir, 'kid50k_full')
    mask = kimg > 0
    ax.plot(kimg[mask], kid[mask] * 1000, 'o-', color=colors[name], label=name, linewidth=2, markersize=4)
ax.set_xlabel('Training progress (kimg)')
ax.set_ylabel('KID ×10³')
ax.set_title('(b) KID over training')
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)

# (c) p evolution
ax = axes[1, 0]
for name, run_dir in runs.items():
    kimg, p, _ = load_stats(run_dir)
    ax.plot(kimg, p, color=colors[name], label=name, linewidth=1.5)
ax.axhline(y=0.8, color='gray', linestyle='--', alpha=0.4)
ax.set_xlabel('Training progress (kimg)')
ax.set_ylabel('Augmentation probability $p$')
ax.set_title('(c) Evolution of $p$')
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)
ax.set_ylim(0, 1.0)

# (d) Final comparison bar chart
ax = axes[1, 1]
names = list(runs.keys())
final_fid = []
final_kid = []
for name, run_dir in runs.items():
    _, fid = load_metrics(run_dir, 'fid50k_full')
    _, kid = load_metrics(run_dir, 'kid50k_full')
    final_fid.append(fid[-1])
    final_kid.append(kid[-1] * 1000)

x = np.arange(len(names))
width = 0.35
bars1 = ax.bar(x - width/2, final_fid, width, label='FID', color=[colors[n] for n in names], alpha=0.8)
ax2 = ax.twinx()
bars2 = ax2.bar(x + width/2, final_kid, width, label='KID ×10³', color=[colors[n] for n in names], alpha=0.4, hatch='//')
ax.set_xlabel('Augmentation pipeline')
ax.set_ylabel('FID (solid bars)')
ax2.set_ylabel('KID ×10³ (hatched bars)')
ax.set_title('(d) Final metrics at 500 kimg')
ax.set_xticks(x)
ax.set_xticklabels(names)
ax.set_ylim(bottom=3)

fig.suptitle('Augmentation Pipeline Ablation — AFHQ Cat 256×256, transfer from FFHQ', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'combined_panel.png'), dpi=200)
plt.savefig(os.path.join(output_dir, 'combined_panel.pdf'))
print('Saved: combined_panel.png / .pdf')

# --------------------------------------------------------------------------
# Print summary table
# --------------------------------------------------------------------------

print('\n' + '='*70)
print('SUMMARY TABLE — Augmentation Pipeline Ablation on AFHQ Cat 256×256')
print('='*70)
print(f'{"Augpipe":<10} {"FID↓":>8} {"KID×10³↓":>10} {"Final p":>8}')
print('-'*40)

for name, run_dir in runs.items():
    _, fid = load_metrics(run_dir, 'fid50k_full')
    _, kid = load_metrics(run_dir, 'kid50k_full')
    kimg, p, _ = load_stats(run_dir)
    print(f'{name:<10} {fid[-1]:>8.2f} {kid[-1]*1000:>10.2f} {p[-1]:>8.3f}')

print('-'*40)
print('All runs: 500 kimg, transfer learning from FFHQ-256, ADA enabled')
print('='*70)
