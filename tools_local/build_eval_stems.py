"""Extract the exact sampled stems used by the baseline eval (results_amp) for paired improved-module evaluation."""
import json
import os
import pandas as pd

ROOT = r'D:\dear'
out = {}
for dom in ['test', 'test_processed']:
    out[dom] = {}
    base = os.path.join(ROOT, 'results_amp', 'corvi', dom)
    for label in ['real', 'fake']:
        d = os.path.join(base, label)
        for fn in sorted(os.listdir(d)):
            if not fn.endswith('.csv'):
                continue
            cat = fn[:-4]
            df = pd.read_csv(os.path.join(d, fn))
            stems = [os.path.splitext(os.path.basename(p))[0] for p in df['path']]
            out[dom][cat] = stems
            print(dom, label, cat, len(stems))

# check stems identical across the two domains per category
for cat in out['test']:
    a = set(out['test'][cat])
    b = set(out['test_processed'].get(cat, []))
    print(cat, 'same stems across domains:', a == b, len(a), len(b))

json.dump(out, open(os.path.join(ROOT, 'eval_stems.json'), 'w'))
all_stems = sorted(set(s for dom in out for cat in out[dom] for s in out[dom][cat]))
json.dump(all_stems, open(os.path.join(ROOT, 'eval_stems_all.json'), 'w'))
print('total unique eval stems:', len(all_stems))
