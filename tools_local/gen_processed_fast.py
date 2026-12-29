"""Parallel, deterministic version of DEAR's process_test_data.py.

Uses the exact official apply_random_transformations() and JPEG saving logic.
Draws per-image seeds sequentially from random.Random(seed) so the transform
distribution matches the official single-process script while running on many cores.
"""
import argparse
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor

from PIL import Image, ImageEnhance
from tqdm import tqdm

IMG_EXT = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}


def official_transform(image, quality, scale_factor, b_f, c_f, s_f, col_f):
    original_width, original_height = image.size
    new_width = int(original_width * scale_factor)
    new_height = int(original_height * scale_factor)
    new_width = max(256, min(1024, new_width))
    new_height = max(256, min(1024, new_height))
    image = image.resize((new_width, new_height))
    image = ImageEnhance.Brightness(image).enhance(b_f)
    image = ImageEnhance.Contrast(image).enhance(c_f)
    image = ImageEnhance.Sharpness(image).enhance(s_f)
    image = ImageEnhance.Color(image).enhance(col_f)
    return image, quality


def process_one(task):
    img_path, out_path, params = task
    quality, scale_factor, b_f, c_f, s_f, col_f = params
    try:
        image = Image.open(img_path).convert('RGB')
        t_img, _ = official_transform(image, quality, scale_factor, b_f, c_f, s_f, col_f)
        out_jpg = os.path.splitext(out_path)[0] + '.jpg'
        t_img.save(out_jpg, format='JPEG', quality=quality)
        return True
    except Exception as e:
        print(f"Error processing {img_path}: {e}", flush=True)
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_root', default=r'D:\dear\data')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--workers', type=int, default=20)
    ap.add_argument('--fake_types', nargs='+',
                    default=['sd', 'Midjourney', 'kandinsky', 'playground', 'pixelart', 'lcm', 'flux', 'wuerstchen', 'amused'])
    ap.add_argument('--real_types', nargs='+', default=['redcaps'])
    ap.add_argument('--max_per_folder', type=int, default=0)
    args = ap.parse_args()

    for label, types in [('real', args.real_types), ('fake', args.fake_types)]:
        for ft in types:
            in_dir = os.path.join(args.data_root, 'test', label, ft)
            out_dir = os.path.join(args.data_root, 'test_processed', label, ft)
            if not os.path.isdir(in_dir):
                print(f"Skip missing {in_dir}")
                continue
            os.makedirs(out_dir, exist_ok=True)
            files = sorted(f for f in os.listdir(in_dir) if os.path.splitext(f)[1].lower() in IMG_EXT)
            if args.max_per_folder > 0:
                files = files[:args.max_per_folder]
            # official draw sequence with seed 42
            rng = random.Random(args.seed)
            tasks = []
            for f in files:
                quality = rng.randint(50, 95)
                ow, oh = 512, 512  # scale uses original size -> draw scale AFTER knowing image size?
                # Official draws quality first, then branch choice, then scale_factor.
                # Since branch choice and scale bounds depend on (ow, oh), pre-reading sizes is needed for exact order.
                tasks.append(f)
            # Do exact official parameter drawing per image in main process (cheap: only reads headers)
            exact_tasks = []
            for f in files:
                rng = random.Random(args.seed) if False else rng
                # reproduce official apply_random_transformations random calls order:
                # 1) quality = random.randint(50,95)
                # 2) random.choice([True, False]) (uses randrange/getrandbits)
                # 3) scale_factor = random.uniform(a, b)
                # 4-7) uniform(0.8,1.2) x4
                q = rng.randint(50, 95)
                branch = rng.choice([True, False])
                # read image size via PIL (lazy header only)
                with Image.open(os.path.join(in_dir, f)) as im0:
                    ow, oh = im0.size
                if branch:
                    sf = rng.uniform(1.0, min(1024 / ow, 1024 / oh))
                else:
                    sf = rng.uniform(max(256 / ow, 256 / oh), 1.0)
                b_f = rng.uniform(0.8, 1.2)
                c_f = rng.uniform(0.8, 1.2)
                s_f = rng.uniform(0.8, 1.2)
                col_f = rng.uniform(0.8, 1.2)
                exact_tasks.append((os.path.join(in_dir, f), os.path.join(out_dir, f),
                                    (q, sf, b_f, c_f, s_f, col_f)))

            ok = 0
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                for res in tqdm(ex.map(process_one, exact_tasks, chunksize=32),
                                total=len(exact_tasks), desc=f"{label}/{ft}"):
                    ok += res
            print(f"[{label}/{ft}] {ok}/{len(files)} -> {out_dir}", flush=True)


if __name__ == '__main__':
    main()
