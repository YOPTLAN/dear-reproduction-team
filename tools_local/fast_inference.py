"""Fast, OOM-safe batched inference producing identical CSVs to DEAR's scripts/bucketed_inference.py.

Key properties:
- Identical model construction & weight loading (uses bucketed_inference.build_detector).
- Identical preprocessing (ToTensor + ImageNet normalize, NO resize/crop).
- Batches within exact decoded-tensor-shape groups (no padding -> logits identical to per-image inference).
- Optional fp16 autocast for speed; --amp flag.
- Oversized images (e.g. redcaps 4464x3312) are run one-by-one with fp16 to fit 8GB VRAM; if still OOM they are skipped and recorded.
- Stem-based deterministic sampling so test and test_processed share the SAME sampled images (paired evaluation).
"""
import argparse
import os
import random
import time
from collections import defaultdict
from pathlib import Path

import pandas as pd
import torch
import tqdm
from PIL import Image

from dear.dataset.transforms import make_normalize
from scripts.bucketed_inference import build_detector, FAKE_TYPES, DEFAULT_CKPTS

IMG_EXT = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tif', '.tiff'}


def load_tensor(item):
    path, transform = item
    with Image.open(path) as im:
        img = im.convert('RGB')
    return transform(img), path


def stem_of(p):
    return os.path.splitext(os.path.basename(p))[0]


def sample_paths(all_paths, max_images, seed):
    if max_images is None or max_images >= len(all_paths):
        return sorted(all_paths)
    # group by stem so sampling is identical between test (.png) and test_processed (.jpg)
    by_stem = {}
    for p in all_paths:
        by_stem.setdefault(stem_of(p), p)
    stems = sorted(by_stem)
    rng = random.Random(seed)
    chosen = sorted(rng.sample(stems, max_images))
    return [by_stem[s] for s in chosen]


def predict_chunk(detector, xs, device, amp):
    with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.float16, enabled=amp):
        logits = detector.predict(xs)
    return logits.float().reshape(-1).cpu().tolist()


def run_folder(detector, folder, transform, batch_size, device, max_images, seed, amp, pool, skipped):
    all_paths = sorted(str(p) for p in Path(folder).iterdir()
                       if p.is_file() and p.suffix.lower() in IMG_EXT)
    all_paths = sample_paths(all_paths, max_images, seed)

    t0 = time.time()
    pbar = tqdm.tqdm(total=len(all_paths), desc=os.path.basename(folder))
    logits_map = {}
    n_done = 0

    # process in chunks; group by actual decoded shape
    for i in range(0, len(all_paths), batch_size):
        chunk = all_paths[i:i + batch_size]
        items = list(pool.map(load_tensor, [(p, transform) for p in chunk]))
        by_shape = defaultdict(list)
        for t, p in items:
            by_shape[tuple(t.shape)].append((t, p))
        for shape, group in by_shape.items():
            pix = shape[1] * shape[2]
            if pix > 1.4e6:
                # oversized: one at a time, fp16 forced, free cache between
                for t, p in group:
                    torch.cuda.empty_cache()
                    try:
                        xs = t.unsqueeze(0).to(device)
                        lg = predict_chunk(detector, xs, device, True)
                        logits_map[p] = lg[0]
                    except RuntimeError as e:
                        if 'out of memory' in str(e).lower():
                            skipped.append(p)
                            torch.cuda.empty_cache()
                        else:
                            raise
                continue
            pix_budget = int(0.7 * 1024 * 1024) if not amp else int(1.4 * 1024 * 1024)
            safe_bs = max(1, min(len(group), pix_budget // max(pix, 1)))
            for j in range(0, len(group), safe_bs):
                sub = group[j:j + safe_bs]
                xs = torch.stack([s[0] for s in sub]).to(device, non_blocking=True)
                try:
                    logits = predict_chunk(detector, xs, device, amp)
                except RuntimeError as e:
                    if 'out of memory' in str(e).lower():
                        torch.cuda.empty_cache()
                        if len(sub) > 1:
                            for t, p in sub:
                                try:
                                    lg = predict_chunk(detector, t.unsqueeze(0).to(device), device, True)
                                    logits_map[p] = lg[0]
                                except RuntimeError as e2:
                                    if 'out of memory' in str(e2).lower():
                                        skipped.append(p)
                                        torch.cuda.empty_cache()
                                    else:
                                        raise
                            continue
                        else:
                            skipped.append(sub[0][1])
                            torch.cuda.empty_cache()
                            continue
                    raise
                for (t, p), l in zip(sub, logits):
                    logits_map[p] = l
        n_done += len(chunk)
        pbar.update(len(chunk))
    pbar.close()

    ordered_paths = [p for p in all_paths if p in logits_map]
    ordered_logits = [logits_map[p] for p in ordered_paths]
    return ordered_paths, ordered_logits, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, choices=['corvi', 'rajan', 'dear_c', 'dear_r'])
    ap.add_argument('--ckpt', default=None)
    ap.add_argument('--data_root', default=r'D:\dear\data')
    ap.add_argument('--results_dir', default=r'D:\dear\results')
    ap.add_argument('--pipeline_name', default=None)
    ap.add_argument('--test_dirnames', nargs='+', default=['test', 'test_processed'])
    ap.add_argument('--fake_types', nargs='+', default=FAKE_TYPES[:9])
    ap.add_argument('--real_types', nargs='+', default=['redcaps'])
    ap.add_argument('--max_images', type=int, default=None)
    ap.add_argument('--sample_seed', type=int, default=0)
    ap.add_argument('--batch_size', type=int, default=8)
    ap.add_argument('--amp', action='store_true')
    ap.add_argument('--out_suffix', default='')
    ap.add_argument('--skip_existing', action='store_true')
    args = ap.parse_args()

    torch.cuda.set_per_process_memory_fraction(0.86)
    torch.backends.cudnn.benchmark = True

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    ckpt_path = args.ckpt or DEFAULT_CKPTS[args.model]
    pipeline_name = args.pipeline_name or args.model

    detector = build_detector(args.model, ckpt_path, device)
    transform = make_normalize('resnet')
    from concurrent.futures import ThreadPoolExecutor
    pool = ThreadPoolExecutor(max_workers=4)
    skipped_all = []
    print(f"[{pipeline_name}] model={args.model} ckpt={ckpt_path} amp={args.amp} max_images={args.max_images}", flush=True)
    gate_info = 'N/A'
    if hasattr(detector, 'model') and hasattr(detector.model, 'gate'):
        gate_info = f"{int((detector.model.gate.gate > 0).sum())}/{detector.model.gate.gate.numel()}"
    print(f"DEAR-c gate nonzero channels: {gate_info}", flush=True)

    for td in args.test_dirnames:
        out_dirname = f"{td}{args.out_suffix}"
        csv_base = os.path.join(args.results_dir, pipeline_name, out_dirname)
        for label, types in [('real', args.real_types), ('fake', args.fake_types)]:
            for ft in types:
                csv_path = os.path.join(csv_base, label, f'{ft}.csv')
                if args.skip_existing and os.path.exists(csv_path):
                    print(f"Skip existing {csv_path}", flush=True)
                    continue
                folder = os.path.join(args.data_root, td, label, ft)
                if not os.path.isdir(folder):
                    print(f"Folder missing: {folder}", flush=True)
                    continue
                skipped = []
                paths, logits, dt = run_folder(detector, folder, transform, args.batch_size,
                                                device, args.max_images, args.sample_seed, args.amp, pool, skipped)
                os.makedirs(os.path.dirname(csv_path), exist_ok=True)
                pd.DataFrame({'path': paths, 'logit': logits}).to_csv(csv_path, index=False)
                skipped_all.extend(skipped)
                print(f"  {label}/{ft}: {len(paths)} imgs (skipped {len(skipped)}), {dt:.1f}s ({len(paths)/max(dt,1e-6):.1f} img/s) -> {csv_path}", flush=True)
    if skipped_all:
        print(f"SKIPPED (OOM even single fp16): {len(skipped_all)} images, e.g. {skipped_all[:5]}", flush=True)
    pool.shutdown()


if __name__ == '__main__':
    main()
