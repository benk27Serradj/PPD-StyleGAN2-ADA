"""Generate Task 1b (Flowers-2k) figures matching Task 1 style."""
import json, os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'serif'
matplotlib.rcParams['font.size'] = 11

runs = {
    'Blit':   'runs/task1b_blit/00000-flowers2k256-mirror-auto1-kimg500-ada-blit-resumeffhq256',
    'BG':     'runs/task1b_bg/00000-flowers2k256-mirror-auto1-kimg500-ada-bg-resumeffhq256',
    'BGC':    'runs/task1b_bg/00001-flowers2k256-mirror-auto1-kimg500-ada-bgc-resumeffhq256',
    'BGCFNC': 'runs/task1b_bg/00002-flowers2k256-mirror-auto1-kimg500-ada-bgcfnc-resumeffhq256',
}
colors = {'Blit':'#e41a1c','BG':'#377eb8','BGC':'#4daf4a','BGCFNC':'#ff7f00'}
output_dir = 'figures'
os.makedirs(output_dir, exist_ok=True)

def load_stats(d):
    kimg, p = [], []
    for l in open(os.path.join(d,'stats.jsonl')):
        x = json.loads(l)
        kimg.append(x['Progress/kimg']['mean'])
        p.append(x['Progress/augment']['mean'])
    return np.array(kimg), np.array(p)

def load_metric(d, name):
    kimg, vals = [], []
    for l in open(os.path.join(d,f'metric-{name}.jsonl')):
        x = json.loads(l)
        k = int(x['snapshot_pkl'].replace('network-snapshot-','').replace('.pkl',''))
        kimg.append(k); vals.append(x['results'][name])
    return np.array(kimg), np.array(vals)

# FID curves
fig, ax = plt.subplots(figsize=(6,4))
for name, d in runs.items():
    k, fid = load_metric(d, 'fid50k_full')
    mask = k > 0
    ax.plot(k[mask], fid[mask], 'o-', color=colors[name], label=name, lw=2, ms=5)
ax.set_xlabel('Training progress (kimg)'); ax.set_ylabel('FID')
ax.set_title('FID over training — Flowers-2k 256×256 (transfer from FFHQ)')
ax.legend(loc='upper right'); ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(output_dir,'fid_curves_flowers.png'), dpi=200)
plt.savefig(os.path.join(output_dir,'fid_curves_flowers.pdf'))
print('Saved: fid_curves_flowers')

# KID curves
fig, ax = plt.subplots(figsize=(6,4))
for name, d in runs.items():
    k, kid = load_metric(d, 'kid50k_full')
    mask = k > 0
    ax.plot(k[mask], kid[mask]*1000, 'o-', color=colors[name], label=name, lw=2, ms=5)
ax.set_xlabel('Training progress (kimg)'); ax.set_ylabel('KID ×10³')
ax.set_title('KID over training — Flowers-2k 256×256')
ax.legend(loc='upper right'); ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(output_dir,'kid_curves_flowers.png'), dpi=200)
plt.savefig(os.path.join(output_dir,'kid_curves_flowers.pdf'))
print('Saved: kid_curves_flowers')

# p evolution
fig, ax = plt.subplots(figsize=(6,4))
for name, d in runs.items():
    k, p = load_stats(d)
    ax.plot(k, p, color=colors[name], label=name, lw=1.5, alpha=0.9)
ax.axhline(y=0.8, color='gray', linestyle='--', alpha=0.5, label='Safety limit (p=0.8)')
ax.set_xlabel('Training progress (kimg)'); ax.set_ylabel('Augmentation probability $p$')
ax.set_title('Evolution of $p$ — Flowers-2k 256×256')
ax.legend(loc='upper left'); ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(output_dir,'p_evolution_flowers.png'), dpi=200)
plt.savefig(os.path.join(output_dir,'p_evolution_flowers.pdf'))
print('Saved: p_evolution_flowers')
