"""Stream-extract LDMFakeDetect data.tar.gz into DEAR's expected data/test layout.

Maps:
  dataset/images/0_real/* (or redcaps/real) -> data/test/real/redcaps/
  dataset/images/<gen>/*                    -> data/test/fake/<normalized_gen>/
  dataset/with_postprocessing/<sub>/*       -> data_aux/with_postprocessing/<sub>/ (aux training pool)
"""
import os
import sys
import tarfile
import time
from collections import Counter

ARCHIVE = sys.argv[1] if len(sys.argv) > 1 else r"D:\dear\downloads\data.tar.gz"
DATA_ROOT = r"D:\dear\data\test"
AUX_ROOT = r"D:\dear\data_aux\with_postprocessing"

REAL_ALIASES = {'0_real', 'real', 'redcaps', '0real'}
GEN_MAP = {
    'sd': 'sd', 'stable_diffusion': 'sd', 'stablediffusion': 'sd', 'ldm': 'sd',
    'midjourney': 'Midjourney', 'mj': 'Midjourney',
    'kandinsky': 'kandinsky',
    'playground': 'playground',
    'pixelart': 'pixelart', 'pixart': 'pixelart',
    'lcm': 'lcm',
    'flux': 'flux',
    'wuerstchen': 'wuerstchen',
    'amused': 'amused',
    'chameleon': 'Chameleon',
    'loki': 'loki',
    'wildrf': 'WildRF',
}


def map_sub(sub):
    sl = sub.lower()
    if sl in REAL_ALIASES:
        return ('real', 'redcaps')
    if sl in GEN_MAP:
        return ('fake', GEN_MAP[sl])
    return ('fake', sub)


def main():
    t0 = time.time()
    counts = Counter()
    ext_counts = Counter()
    top_dirs = Counter()
    raw_sub_map = {}
    real_dir_name = None

    with tarfile.open(ARCHIVE, mode="r|gz") as tf:
        for member in tf:
            if not member.isfile():
                continue
            name = member.name.lstrip("./")
            parts = name.split("/")
            rel = None
            for i, p in enumerate(parts):
                if p == "images" and i + 2 < len(parts):
                    raw_sub = parts[i + 1]
                    kind, sub = map_sub(raw_sub)
                    raw_sub_map[f"{raw_sub}"] = f"{kind}/{sub}"
                    fname = parts[-1]
                    rel = (kind, sub, fname)
                    if kind == 'real':
                        real_dir_name = raw_sub
                    break
                elif p == "with_postprocessing" and i + 2 < len(parts):
                    raw_sub = parts[i + 1]
                    _, sub = map_sub(raw_sub)
                    fname = parts[-1]
                    rel = ("aux", sub, fname)
                    break
            if rel is None:
                top_dirs["/".join(parts[:3])] += 1
                continue

            kind, sub, fname = rel
            if kind == "real":
                out_dir = os.path.join(DATA_ROOT, "real", sub)
            elif kind == "fake":
                out_dir = os.path.join(DATA_ROOT, "fake", sub)
            else:
                out_dir = os.path.join(AUX_ROOT, sub)
            os.makedirs(out_dir, exist_ok=True)
            out_path = os.path.join(out_dir, fname)
            src = tf.extractfile(member)
            if src is None:
                continue
            with open(out_path, "wb") as out:
                while True:
                    chunk = src.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
            counts[f"{kind}/{sub}"] += 1
            ext_counts[os.path.splitext(fname)[1].lower()] += 1

            total = sum(counts.values())
            if total % 5000 == 0:
                el = time.time() - t0
                print(f"[{el:6.0f}s] extracted {total} files... latest={kind}/{sub}", flush=True)

    el = time.time() - t0
    print(f"\nExtraction finished in {el/60:.1f} min. Total extracted: {sum(counts.values())}", flush=True)
    print(f"Real source folder name in archive: {real_dir_name}", flush=True)
    print("Raw subfolder mapping:", raw_sub_map, flush=True)
    for k in sorted(counts):
        print(f"  {k:<45} {counts[k]:>8} files", flush=True)
    print("Extensions:", dict(ext_counts), flush=True)
    print("Unmatched top prefixes:", dict(top_dirs.most_common(10)), flush=True)


if __name__ == "__main__":
    main()
