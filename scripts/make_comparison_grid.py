"""
Create a side-by-side comparison grid of generated images from each augpipe run,
similar to the paper's Figures 12-16.
Also creates a reals vs fakes comparison.
"""

import os
from PIL import Image, ImageDraw, ImageFont

output_dir = 'figures'
os.makedirs(output_dir, exist_ok=True)

runs = {
    'Blit (FID 4.25)': 'runs/task1_blit/00000-afhqcat256-mirror-auto1-kimg500-ada-blit-resumeffhq256/fakes000500.png',
    'BG (FID 4.13)': 'runs/task1_bg/00000-afhqcat256-mirror-auto1-kimg500-ada-bg-resumeffhq256/fakes000500.png',
    'BGC (FID 4.06)': 'runs/task1_bgc/00000-afhqcat256-mirror-auto1-kimg500-ada-bgc-resumeffhq256/fakes000500.png',
    'BGCFNC (FID 3.87)': 'runs/task1_bgcfnc/00000-afhqcat256-mirror-auto1-kimg500-ada-bgcfnc-resumeffhq256/fakes000500.png',
}

reals_path = 'runs/task1_blit/00000-afhqcat256-mirror-auto1-kimg500-ada-blit-resumeffhq256/reals.png'

# --------------------------------------------------------------------------
# Figure: 4-panel comparison of final generated images
# --------------------------------------------------------------------------

images = []
labels = []
for label, path in runs.items():
    img = Image.open(path)
    # Crop to top-left 5x5 grid (each image is ~48px in the grid at 256 res)
    # The full grid is too dense, let's crop a representative section
    w, h = img.size
    # Take top-left quarter for cleaner view
    img_crop = img.crop((0, 0, w//2, h//2))
    images.append(img_crop)
    labels.append(label)

# Also add reals
reals_img = Image.open(reals_path)
w, h = reals_img.size
reals_crop = reals_img.crop((0, 0, w//2, h//2))

# Create comparison: reals on top, then 4 augpipe results
label_height = 30
total_w = images[0].width
total_h = label_height + reals_crop.height + label_height * 4 + sum(img.height for img in images)

# Simpler approach: 2x3 grid (reals + 4 runs)
cols = 2
rows = 3
cell_w = images[0].width
cell_h = images[0].height + label_height

canvas = Image.new('RGB', (cols * cell_w, rows * cell_h), 'white')
draw = ImageDraw.Draw(canvas)

try:
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
except:
    font = ImageFont.load_default()

all_items = [('Real images', reals_crop)] + [(l, im) for l, im in zip(labels, images)]

# If we have 5 items, pad to 6 for 2x3 grid
all_items.append(('', Image.new('RGB', (cell_w, images[0].height), 'white')))

for idx, (label, img) in enumerate(all_items):
    col = idx % cols
    row = idx // cols
    x = col * cell_w
    y = row * cell_h

    # Draw label
    draw.rectangle([x, y, x + cell_w, y + label_height], fill='white')
    if label:
        draw.text((x + 10, y + 5), label, fill='black', font=font)

    # Paste image
    canvas.paste(img, (x, y + label_height))

canvas.save(os.path.join(output_dir, 'comparison_grid.png'))
canvas.save(os.path.join(output_dir, 'comparison_grid.pdf'))
print(f'Saved: comparison_grid.png ({canvas.width}x{canvas.height})')

# --------------------------------------------------------------------------
# Figure: Training progression for best run (BGCFNC)
# --------------------------------------------------------------------------

progression_snaps = [
    ('0 kimg (init)', 'runs/task1_bgcfnc/00000-afhqcat256-mirror-auto1-kimg500-ada-bgcfnc-resumeffhq256/fakes_init.png'),
    ('100 kimg', 'runs/task1_bgcfnc/00000-afhqcat256-mirror-auto1-kimg500-ada-bgcfnc-resumeffhq256/fakes000100.png'),
    ('300 kimg', 'runs/task1_bgcfnc/00000-afhqcat256-mirror-auto1-kimg500-ada-bgcfnc-resumeffhq256/fakes000300.png'),
    ('500 kimg', 'runs/task1_bgcfnc/00000-afhqcat256-mirror-auto1-kimg500-ada-bgcfnc-resumeffhq256/fakes000500.png'),
]

prog_images = []
for label, path in progression_snaps:
    img = Image.open(path)
    w, h = img.size
    # Crop top-left section
    img_crop = img.crop((0, 0, w//3, h//3))
    prog_images.append((label, img_crop))

cols = 4
cell_w = prog_images[0][1].width
cell_h = prog_images[0][1].height + label_height

canvas2 = Image.new('RGB', (cols * cell_w, cell_h), 'white')
draw2 = ImageDraw.Draw(canvas2)

for idx, (label, img) in enumerate(prog_images):
    x = idx * cell_w
    draw2.rectangle([x, 0, x + cell_w, label_height], fill='white')
    draw2.text((x + 10, 5), label, fill='black', font=font)
    canvas2.paste(img, (x, label_height))

canvas2.save(os.path.join(output_dir, 'training_progression.png'))
canvas2.save(os.path.join(output_dir, 'training_progression.pdf'))
print(f'Saved: training_progression.png ({canvas2.width}x{canvas2.height})')

print('\nDone! All comparison figures generated.')
