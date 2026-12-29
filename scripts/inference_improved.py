#!/usr/bin/env python3
"""Single-image / folder inference for Part 2 improved models (CR / DR modules).

Usage:
  python scripts/inference_improved.py --ckpt_base checkpoints/dear_c/model_best.pth \
      --module_ckpt results_improved/dear_c_cr_dr.pth --input path/to/images
"""
import argparse
from pathlib import Path

import torch
import torchvision.transforms as transforms
from PIL import Image

from dear.detector.improved_detector import ImprovedDearDetector

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
SUPPORTED_EXT = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tif', '.tiff'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt_base', default=r'D:\dear\checkpoints\dear_c\model_best.pth')
    ap.add_argument('--module_ckpt', required=True)
    ap.add_argument('--name', default='DEAR-c + Ours')
    ap.add_argument('--input', required=True)
    args = ap.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    det = ImprovedDearDetector(args.ckpt_base, args.module_ckpt, device=device)
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    p = Path(args.input)
    images = sorted(str(f) for f in p.iterdir() if f.suffix.lower() in SUPPORTED_EXT) if p.is_dir() else [str(p)]

    print(f"[{args.name}] module_ckpt={args.module_ckpt}  base={args.ckpt_base}  device={device}")
    print(f"Modules: CR={det.stack.use_cr}, DR={det.stack.use_dr}, train_fc={det.stack.train_fc}")
    print(f"{'image':<50} {'logit':>9} {'p(fake)':>9}  verdict")
    print('-' * 84)
    for ip in images:
        img = Image.open(ip).convert('RGB')
        x = tf(img).unsqueeze(0).to(device)
        with torch.no_grad():
            logit = det.predict(x).reshape(-1)[0].item()
        prob = torch.sigmoid(torch.tensor(logit)).item()
        print(f"{Path(ip).name:<50} {logit:>9.4f} {prob:>9.4f}  {'FAKE' if logit > 0 else 'REAL'}", flush=True)


if __name__ == '__main__':
    main()
