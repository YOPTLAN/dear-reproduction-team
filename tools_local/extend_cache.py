"""Extend the DEAR-c feature cache with any eval-set stems (from eval_stems.json) missing from the cache.

So that improved-module evaluation can use exactly the same 300 images/subset as the baseline table.
"""
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import torch
from PIL import Image

from dear.dataset.transforms import make_normalize
from dear.detector.corvi_mask_gated_detector import CorviMaskGatedDetector

IMG_EXT = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}


def load_tensor(p, tf):
    with Image.open(p) as im:
        img = im.convert('RGB')
    return tf(img), p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', default=r'D:\dear\feature_cache_dear_c.pt')
    ap.add_argument('--eval_stems', default=r'D:\dear\eval_stems.json')
    ap.add_argument('--data_root', default=r'D:\dear\data')
    ap.add_argument('--ckpt', default=r'D:\dear\checkpoints\dear_c\model_best.pth')
    ap.add_argument('--batch_size', type=int, default=8)
    args = ap.parse_args()

    torch.cuda.set_per_process_memory_fraction(0.86)
    torch.backends.cudnn.benchmark = True
    device = 'cuda'
    cache = torch.load(args.cache, weights_only=False)
    have = set(zip(cache['dataset'], cache['category'], cache['stem']))
    ev = json.load(open(args.eval_stems))

    extra = []
    missing_files = []
    for dom, cats in ev.items():
        for cat, stems in cats.items():
            label = 'real' if cat == 'redcaps' else 'fake'
            d = os.path.join(args.data_root, dom, label, cat)
            for st in stems:
                if (dom, cat, st) in have:
                    continue
                found = None
                for ext in IMG_EXT:
                    p = os.path.join(d, st + ext)
                    if os.path.exists(p):
                        found = p
                        break
                if found is None:
                    missing_files.append((dom, cat, st))
                    continue
                extra.append((found, dom, cat, 0 if label == 'real' else 1, st, 'eval'))
    print(f'eval entries missing from cache: {len(extra)} to extract; files not found: {len(missing_files)}', flush=True)
    if missing_files[:10]:
        print('not found examples:', missing_files[:10], flush=True)

    if not extra:
        print('nothing to do')
        return

    det = CorviMaskGatedDetector(device=device)
    det.load(args.ckpt)
    det.eval()
    tf = make_normalize('resnet')
    pool = ThreadPoolExecutor(max_workers=4)
    N = len(extra)
    means = [None] * N
    maxes = [None] * N
    t0 = time.time()

    # probe sizes to bucket
    from collections import defaultdict
    buckets = defaultdict(list)
    for j, (p, *_rest) in enumerate(extra):
        try:
            with Image.open(p) as im:
                buckets[im.size].append(j)
        except Exception as e:
            print('bad image', p, e)
    with torch.no_grad():
        for sz, idxs in sorted(buckets.items(), key=lambda kv: -len(kv[1])):
            pix = sz[0] * sz[1]
            pix_budget = int(1.4 * 1024 * 1024)
            safe_bs = max(1, min(args.batch_size, pix_budget // max(pix, 1)))
            for i in range(0, len(idxs), safe_bs):
                bidx = idxs[i:i + safe_bs]
                items = list(pool.map(lambda j: load_tensor(extra[j][0], tf), bidx))
                xs = torch.stack([t for t, _ in items]).to(device)
                try:
                    with torch.amp.autocast('cuda', dtype=torch.float16, enabled=True):
                        fmap = det.model.forward_features(xs)
                    mm = fmap.mean(dim=(2, 3)).float().cpu()
                    mx = fmap.amax(dim=(2, 3)).float().cpu()
                    for q, j in enumerate(bidx):
                        means[j] = mm[q]
                        maxes[j] = mx[q]
                except RuntimeError as e:
                    if 'out of memory' in str(e).lower():
                        torch.cuda.empty_cache()
                        print('oom sub-batch, retry singles', flush=True)
                        for q, j in enumerate(bidx):
                            try:
                                xs1 = items[q][0].unsqueeze(0).to(device)
                                with torch.amp.autocast('cuda', dtype=torch.float16, enabled=True):
                                    fmap = det.model.forward_features(xs1)
                                means[j] = fmap.mean(dim=(2, 3)).float().cpu()[0]
                                maxes[j] = fmap.amax(dim=(2, 3)).float().cpu()[0]
                            except RuntimeError as e2:
                                if 'out of memory' in str(e2).lower():
                                    torch.cuda.empty_cache()
                                    print('skip OOM', extra[j][0])
                                else:
                                    raise
                    else:
                        raise
            print(f'extended {sum(m is not None for m in means)}/{N} ({time.time()-t0:.0f}s)', flush=True)
    pool.shutdown()

    keep = [j for j in range(N) if means[j] is not None]
    new = {
        'mean': torch.stack([means[j] for j in keep]),
        'max': torch.stack([maxes[j] for j in keep]),
        'label': torch.tensor([extra[j][3] for j in keep], dtype=torch.long),
        'dataset': [extra[j][1] for j in keep],
        'category': [extra[j][2] for j in keep],
        'stem': [extra[j][4] for j in keep],
        'split': [extra[j][5] for j in keep],
        'path': [extra[j][0] for j in keep],
    }
    merged = {}
    for k in ['mean', 'max']:
        merged[k] = torch.cat([cache[k], new[k]], dim=0)
    for k in ['label']:
        merged[k] = torch.cat([cache[k], new[k]], dim=0)
    for k in ['dataset', 'category', 'stem', 'split', 'path']:
        merged[k] = list(cache[k]) + list(new[k])
    merged['eval_extra_added'] = len(keep)
    torch.save(merged, args.cache)
    print(f'cache extended: {len(cache["label"])} -> {len(merged["label"])}', flush=True)


if __name__ == '__main__':
    main()
