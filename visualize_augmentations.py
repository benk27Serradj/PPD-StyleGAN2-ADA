"""
Script de visualisation des augmentations StyleGAN2-ADA
Task 4 - Ramadan
"""

import os
import sys
import torch
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from training.augment import AugmentPipe

INPUT_DIR = "../outputs/afhqcat"
OUTPUT_DIR = "../outputs/augmentation_viz"
P_VALUES = [0.2, 0.5, 0.8, 1.0]
IMG_SIZE = 256
NUM_IMAGES = 3

os.makedirs(OUTPUT_DIR, exist_ok=True)

AUGPIPE_CONFIGS = {
    'blit':   dict(xflip=1, rotate90=1, xint=1),
    'geom':   dict(scale=1, rotate=1, aniso=1, xfrac=1),
    'color':  dict(brightness=1, contrast=1, lumaflip=1, hue=1, saturation=1),
    'filter': dict(imgfilter=1),
    'noise':  dict(noise=1),
    'cutout': dict(cutout=1),
}
AUGPIPE_NAMES = list(AUGPIPE_CONFIGS.keys())

def load_image_as_tensor(path, size=256):
    img = Image.open(path).convert("RGB")
    img = img.resize((size, size), Image.LANCZOS)
    arr = np.array(img).astype(np.float32) / 127.5 - 1.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)

def tensor_to_pil(tensor):
    arr = tensor.squeeze(0).permute(1, 2, 0).detach().cpu().numpy()
    arr = np.clip((arr + 1.0) * 127.5, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)

def get_font(size=14):
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", size)
    except:
        return ImageFont.load_default()

def apply_augmentation(tensor, aug_name, p_val):
    pipe = AugmentPipe(**AUGPIPE_CONFIGS[aug_name])
    pipe.p.copy_(torch.tensor(p_val))
    pipe.eval()
    with torch.no_grad():
        return pipe(tensor.clone())

def create_augmentation_grid(source_tensor):
    rows = ['Original'] + AUGPIPE_NAMES
    cell_w = cell_h = IMG_SIZE
    label_w, label_h, padding = 100, 35, 4
    grid_w = label_w + len(P_VALUES) * (cell_w + padding) + padding
    grid_h = label_h + len(rows) * (cell_h + padding) + padding
    grid = Image.new('RGB', (grid_w, grid_h), (30, 30, 30))
    draw = ImageDraw.Draw(grid)
    font = get_font(14)
    font_small = get_font(12)
    for j, p in enumerate(P_VALUES):
        x = label_w + j * (cell_w + padding) + padding + cell_w // 2
        draw.text((x, padding), f'p={p}', fill=(255,220,100), font=font, anchor="mt")
    for i, row in enumerate(rows):
        y = label_h + i * (cell_h + padding) + padding
        draw.text((padding, y + cell_h//2), row, fill=(200,200,200), font=font_small, anchor="lm")
        for j, p in enumerate(P_VALUES):
            x = label_w + j * (cell_w + padding) + padding
            if row == 'Original':
                img = tensor_to_pil(source_tensor).resize((cell_w, cell_h), Image.LANCZOS)
            else:
                try:
                    img = tensor_to_pil(apply_augmentation(source_tensor, row, p)).resize((cell_w, cell_h), Image.LANCZOS)
                except Exception as e:
                    img = Image.new('RGB', (cell_w, cell_h), (150,30,30))
                    ImageDraw.Draw(img).text((5, cell_h//2), str(e)[:40], fill=(255,255,255), font=font_small)
            grid.paste(img, (x, y))
    return grid

def create_per_augmentation_grid(source_tensors, aug_name):
    cell_w = cell_h = IMG_SIZE
    label_w, label_h, padding = 30, 55, 4
    cols = ['Original'] + [f'p={p}' for p in P_VALUES]
    grid_w = label_w + len(cols) * (cell_w + padding) + padding
    grid_h = label_h + len(source_tensors) * (cell_h + padding) + padding
    grid = Image.new('RGB', (grid_w, grid_h), (20, 20, 20))
    draw = ImageDraw.Draw(grid)
    font = get_font(16)
    font_small = get_font(12)
    draw.text((grid_w//2, padding+5), f'Augmentation : {aug_name.upper()}', fill=(255,220,50), font=font, anchor="mt")
    for j, col in enumerate(cols):
        x = label_w + j * (cell_w + padding) + padding + cell_w // 2
        draw.text((x, label_h-20), col, fill=(180,220,255), font=font_small, anchor="mt")
    for i, src in enumerate(source_tensors):
        y = label_h + i * (cell_h + padding) + padding
        for j, col in enumerate(cols):
            x = label_w + j * (cell_w + padding) + padding
            if col == 'Original':
                img = tensor_to_pil(src)
            else:
                p_val = P_VALUES[j-1]
                try:
                    img = tensor_to_pil(apply_augmentation(src, aug_name, p_val))
                except:
                    img = Image.new('RGB', (cell_w, cell_h), (100,30,30))
            grid.paste(img.resize((cell_w, cell_h), Image.LANCZOS), (x, y))
    return grid

def main():
    print("=" * 60)
    print("Visualisation des augmentations StyleGAN2-ADA")
    print("=" * 60)
    all_files = sorted([f for f in os.listdir(INPUT_DIR) if f.endswith('.png')])
    if not all_files:
        print("ERREUR : Aucune image trouvee")
        return
    selected = all_files[:NUM_IMAGES]
    tensors = [load_image_as_tensor(os.path.join(INPUT_DIR, f)) for f in selected]
    print(f"Images : {selected}")
    print("\n[1/2] Grilles completes...")
    for idx, (t, f) in enumerate(zip(tensors, selected)):
        out = os.path.join(OUTPUT_DIR, f"grid_complete_img{idx+1}.png")
        create_augmentation_grid(t).save(out)
        print(f"  Sauvegarde : {out}")
    print("\n[2/2] Grilles par augmentation...")
    for aug in AUGPIPE_NAMES:
        out = os.path.join(OUTPUT_DIR, f"grid_{aug}.png")
        create_per_augmentation_grid(tensors, aug).save(out)
        print(f"  {aug} -> {out}")
    print("\nTERMINE !")

if __name__ == "__main__":
    main()
