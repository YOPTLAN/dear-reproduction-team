"""Verify the saved improved checkpoint reproduces the cached-statistics logits on actual images."""
import os
import torch
from PIL import Image
import torchvision.transforms as T

from dear.detector.improved_detector import ImprovedDearDetector
from dear.detector.improved_modules import ImprovedHeadStack

cache = torch.load(r'D:\dear\feature_cache_dear_c.pt', weights_only=False)
keys = list(zip(cache['dataset'], cache['category'], cache['stem']))
kmap = {k: i for i, k in enumerate(keys)}

det = ImprovedDearDetector(r'D:\dear\checkpoints\dear_c\model_best.pth',
                           r'D:\dear\results_improved_mix\dear_c_cr_dr.pth', device='cuda')
tf = T.Compose([T.ToTensor(), T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])

# pick 8 eval entries of various categories/domains
picked = []
for dom in ['test', 'test_processed']:
    for cat in ['redcaps', 'sd', 'flux', 'Midjourney']:
        for i in range(len(keys)):
            if keys[i][0] == dom and keys[i][1] == cat:
                picked.append((dom, cat, keys[i][2]))
                break
print('picked:', picked)
maxdiff = 0
for dom, cat, stem in picked:
    # find actual file path in cache
    idx = kmap[(dom, cat, stem)]
    p = cache['path'][idx]
    im = Image.open(p).convert('RGB')
    x = tf(im).unsqueeze(0).cuda()
    with torch.no_grad():
        l_end = det.predict(x).reshape(-1)[0].item()
        # cached-stats route
        mm = cache['mean'][idx:idx+1].cuda()
        mx = cache['max'][idx:idx+1].cuda()
        l_cache = det.stack.forward_from_stats(mm, mx).item()
    print(f'{dom:15s} {cat:10s} {stem:24s} end2end={l_end:9.4f} cached={l_cache:9.4f} diff={abs(l_end-l_cache):.4f}')
    maxdiff = max(maxdiff, abs(l_end - l_cache))
print('max abs diff end2end vs cached-stats:', maxdiff)
