"""Comparison grid for Flowers-2k: reals + 4 augpipe outputs."""
import os
from PIL import Image, ImageDraw, ImageFont

output_dir = 'figures'
os.makedirs(output_dir, exist_ok=True)

runs = {
    'Blit (FID 18.08)':   'runs/task1b_blit/00000-flowers2k256-mirror-auto1-kimg500-ada-blit-resumeffhq256/fakes000500.png',
    'BG (FID 24.78)':     'runs/task1b_bg/00000-flowers2k256-mirror-auto1-kimg500-ada-bg-resumeffhq256/fakes000500.png',
    'BGC (FID 16.83)':    'runs/task1b_bg/00001-flowers2k256-mirror-auto1-kimg500-ada-bgc-resumeffhq256/fakes000500.png',
    'BGCFNC (FID 16.42)': 'runs/task1b_bg/00002-flowers2k256-mirror-auto1-kimg500-ada-bgcfnc-resumeffhq256/fakes000500.png',
}
reals_path = 'runs/task1b_blit/00000-flowers2k256-mirror-auto1-kimg500-ada-blit-resumeffhq256/reals.png'

images, labels = [], []
for label, path in runs.items():
    img = Image.open(path)
    w,h = img.size
    images.append(img.crop((0,0,w//2,h//2)))
    labels.append(label)

reals = Image.open(reals_path)
w,h = reals.size
reals_crop = reals.crop((0,0,w//2,h//2))

label_height = 30
cols, rows = 2, 3
cell_w, cell_h = images[0].width, images[0].height + label_height

canvas = Image.new('RGB', (cols*cell_w, rows*cell_h), 'white')
draw = ImageDraw.Draw(canvas)
try:
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
except:
    font = ImageFont.load_default()

items = [('Real images', reals_crop)] + list(zip(labels, images))
items.append(('', Image.new('RGB', (cell_w, images[0].height), 'white')))

for idx, (label, img) in enumerate(items):
    col, row = idx % cols, idx // cols
    x, y = col*cell_w, row*cell_h
    draw.rectangle([x, y, x+cell_w, y+label_height], fill='white')
    if label:
        draw.text((x+10, y+5), label, fill='black', font=font)
    canvas.paste(img, (x, y+label_height))

canvas.save(os.path.join(output_dir,'comparison_grid_flowers.png'))
canvas.save(os.path.join(output_dir,'comparison_grid_flowers.pdf'))
print(f'Saved: comparison_grid_flowers ({canvas.width}x{canvas.height})')
