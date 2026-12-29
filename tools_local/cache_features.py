"""Cache exact spatial mean & max of DEAR-c's GATED layer4 feature map per image.

Because CR's scale s > 0 is constant per channel, both mean and max over spatial dims
are exactly equivariant to channel scaling, so (mean, max) suffice to compute exact
logits for DEAR-c, +CR, +DR, and +CR+DR without re-running the backbone.

Stem-based sampling ensures the same stems are used in test and test_processed.
Global shape bucketing (probe PIL size) + safe pixel budget avoids OOM and cudnn re-benchmarking.
"""
import argparse
import os
import random
import time
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import tqdm
from PIL import Image

from dear.dataset.transforms import make_normalize
from dear.detector.corvi_mask_gated_detector import CorviMaskGatedDetector
from scripts.bucketed_inference import FAKE_TYPES

IMG_EXT = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}


def load_tensor(args):
    p, tf = args
    with Image.open(p) as im:
        img = im.convert('RGB')
    return tf(img), p


def stem_of(path):
    return os.path.splitext(os.path.basename(path))[0]


def collect_category(folder, dataset_name, category, label, max_per_cat, seed):
    paths = sorted(str(p) for p in Path(folder).iterdir() if p.is_file() and p.suffix.lower() in IMG_EXT)
    by_stem = {}
    for p in paths:
        by_stem.setdefault(stem_of(p), p)
    stems = sorted(by_stem)
    if max_per_cat and max_per_cat < len(stems):
        rng = random.Random(seed)
        stems = sorted(rng.sample(stems, max_per_cat))
    items = []
    for st in stems:
        p = by_stem[st]
        h = zlib.crc32(st.encode('utf-8')) % 100
        split = 'trainval' if h < 50 else 'test'
        items.append((p, dataset_name, category, label, st, split))
    return items


def probe(p):
    try:
        with Image.open(p) as im:
            return im.size
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default=r'D:\dear\checkpoints\dear_c\model_best.pth')
    ap.add_argument('--data_root', default=r'D:\dear\data')
    ap.add_argument('--test_dirnames', nargs='+', default=['test', 'test_processed'])
    ap.add_argument('--fake_types', nargs='+', default=FAKE_TYPES)
    ap.add_argument('--max_per_cat', type=int, default=1000)
    ap.add_argument('--batch_size', type=int, default=8)
    ap.add_argument('--amp', action='store_true')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    torch.cuda.set_per_process_memory_fraction(0.86)
    torch.backends.cudnn.benchmark = True
    device = 'cuda'

    det = CorviMaskGatedDetector(device=device)
    det.load(args.ckpt)
    det.eval()
    print(f'Loaded DEAR-c ckpt; gate channels kept = {int((det.model.gate.gate > 0).sum())}', flush=True)

    manifest = []
    for td in args.test_dirnames:
        for label, cats in [(0, ['redcaps']), (1, args.fake_types)]:
            for cat in cats:
                folder = os.path.join(args.data_root, td, 'real' if label == 0 else 'fake', cat)
                if not os.path.isdir(folder):
                    print(f'Missing folder, skipped: {folder}', flush=True)
                    continue
                items = collect_category(folder, td, cat, label, args.max_per_cat, seed=0)
                manifest.extend(items)
    N = len(manifest)
    print(f'Total images to cache: {N}', flush=True)

    with ThreadPoolExecutor(max_workers=8) as ex:
        sizes = list(tqdm.tqdm(ex.map(lambda m: probe(m[0]), manifest), total=N, desc='probe sizes'))
    buckets = defaultdict(list)
    for j, sz in enumerate(sizes):
        if sz is not None:
            buckets[sz].append(j)
    print(f'{len(buckets)} distinct image sizes', flush=True)

    means = [None] * N
    maxes = [None] * N
    tf = make_normalize('resnet')
    pool = ThreadPoolExecutor(max_workers=4)
    t0 = time.time()
    done = 0
    skipped = 0

    with torch.no_grad():
        for sz, idxs in sorted(buckets.items(), key=lambda kv: -len(kv[1])):
            pix = sz[0] * sz[1]
            if pix > 1.4e6:
                # oversized: one-by-one fp16 with cache clear
                for j in idxs:
                    torch.cuda.empty_cache()
                    try:
                        t, p = load_tensor((manifest[j][0], tf))
                        xs = t.unsqueeze(0).to(device)
                        with torch.amp.autocast('cuda', dtype=torch.float16, enabled=True):
                            fmap = det.model.forward_features(xs)
                        means[j] = fmap.mean(dim=(2, 3)).float().cpu()[0]
                        maxes[j] = fmap.amax(dim=(2, 3)).float().cpu()[0]
                    except RuntimeError as e:
                        if 'out of memory' in str(e).lower():
                            skipped += 1
                            torch.cuda.empty_cache()
                        else:
                            raise
                    done += 1
                    if done % 200 == 0:
                        print(f'Cached {done}/{N} ({done/(time.time()-t0):.1f} img/s)', flush=True)
                continue
            pix_budget = int(1.4 * 1024 * 1024) if args.amp else int(0.7 * 1024 * 1024)
            safe_bs = max(1, min(args.batch_size, pix_budget // max(pix, 1)))
            for i in range(0, len(idxs), safe_bs):
                bidx = idxs[i:i + safe_bs]
                items = list(pool.map(load_tensor, [(manifest[j][0], tf) for j in bidx]))
                # verify actual shapes; fall back to single if mismatch
                shapes = set(tuple(t.shape) for t, _ in items)
                if len(shapes) > 1:
                    for j, (t, _) in zip(bidx, items):
                        xs = t.unsqueeze(0).to(device)
                        with torch.amp.autocast('cuda', dtype=torch.float16, enabled=args.amp):
                            fmap = det.model.forward_features(xs)
                        means[j] = fmap.mean(dim=(2, 3)).float().cpu()[0]
                        maxes[j] = fmap.amax(dim=(2, 3)).float().cpu()[0]
                else:
                    xs = torch.stack([t for t, _ in items]).to(device)
                    try:
                        with torch.amp.autocast('cuda', dtype=torch.float16, enabled=args.amp):
                            fmap = det.model.forward_features(xs)
                        mm = fmap.mean(dim=(2, 3)).float().cpu()
                        mx = fmap.amax(dim=(2, 3)).float().cpu()
                        for q, j in enumerate(bidx):
                            means[j] = mm[q]
                            maxes[j] = mx[q]
                    except RuntimeError as e:
                        if 'out of memory' in str(e).lower():
                            torch.cuda.empty_cache()
                            for q, j in enumerate(bidx):
                                try:
                                    xs1 = items[q][0].unsqueeze(0).to(device)
                                    with torch.amp.autocast('cuda', dtype=torch.float16, enabled=True):
                                        fmap = det.model.forward_features(xs1)
                                    means[j] = fmap.mean(dim=(2, 3)).float().cpu()[0]
                                    maxes[j] = fmap.amax(dim=(2, 3)).float().cpu()[0]
                                except RuntimeError as e2:
                                    if 'out of memory' in str(e2).lower():
                                        skipped += 1
                                        torch.cuda.empty_cache()
                                    else:
                                        raise
                        else:
                            raise
                done += len(bidx)
                if done % 500 < len(bidx) or done == N:
                    print(f'Cached {done}/{N} ({done/(time.time()-t0):.1f} img/s)', flush=True)
    pool.shutdown()

    keep = [j for j in range(N) if means[j] is not None]
    print(f'Kept {len(keep)}/{N}, skipped {skipped}', flush=True)
    data = {
        'mean': torch.stack([means[j] for j in keep]),
        'max': torch.stack([maxes[j] for j in keep]),
        'label': torch.tensor([manifest[j][3] for j in keep], dtype=torch.long),
        'dataset': [manifest[j][1] for j in keep],
        'category': [manifest[j][2] for j in keep],
        'stem': [manifest[j][4] for j in keep],
        'split': [manifest[j][5] for j in keep],
        'path': [manifest[j][0] for j in keep],
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save(data, args.out)
    print(f'Saved feature cache ({len(keep)} images) to {args.out}', flush=True)


if __name__ == '__main__':
    main()
