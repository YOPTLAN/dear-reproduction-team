"""Render terminal-style screenshots (PNG) from real captured outputs for the assignment report."""
import os
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(r'D:\dear')
OUT = ROOT / 'assets' / 'screenshots'
OUT.mkdir(parents=True, exist_ok=True)

FONT_CJK = r'C:\Windows\Fonts\msyh.ttc'
FONT_MONO = r'C:\Windows\Fonts\consola.ttf'
if not os.path.exists(FONT_MONO):
    FONT_MONO = r'C:\Windows\Fonts\cour.ttf'


def has_cjk(s):
    return any('\u4e00' <= c <= '\u9fff' for c in s)


def render(title, lines, out_path, width=1500, font_size=19, line_h=26, max_cols=118):
    f_cjk = ImageFont.truetype(FONT_CJK, font_size)
    f_mono = ImageFont.truetype(FONT_MONO, font_size)
    f_title = ImageFont.truetype(FONT_CJK, 20)

    wrapped = []
    for ln in lines:
        ln = ln.replace('\t', '    ').rstrip()
        if len(ln) <= max_cols:
            wrapped.append(ln)
        else:
            for part in textwrap.wrap(ln, max_cols, break_long_words=True, replace_whitespace=False):
                wrapped.append(part)
    pad_x, pad_top = 26, 64
    H = pad_top + len(wrapped) * line_h + 26
    W = width
    img = Image.new('RGB', (W, H), (30, 30, 30))
    dr = ImageDraw.Draw(img)
    # title bar
    dr.rectangle([0, 0, W, 44], fill=(50, 50, 55))
    for i, col in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
        dr.ellipse([18 + i * 26, 14, 34 + i * 26, 30], fill=col)
    dr.text((120, 10), title, font=f_title, fill=(220, 220, 220))

    y = pad_top
    for ln in wrapped:
        font = f_cjk if has_cjk(ln) else f_mono
        # simple color highlights
        color = (220, 220, 220)
        if ln.startswith('PS ') or ln.startswith('$ ') or ln.startswith('>>>'):
            color = (86, 182, 194)
        if 'Traceback' in ln or 'Error' in ln:
            color = (255, 120, 120)
        if ln.startswith('==') or ln.startswith('---'):
            color = (110, 200, 120)
        dr.text((pad_x, y), ln, font=font, fill=color)
        y += line_h
    img.save(out_path)
    print(f'saved {out_path} ({W}x{H})')


def main():
    txt_dir = ROOT / 'assets' / 'screenshot_text'
    for p in sorted(txt_dir.glob('*.txt')):
        title = p.stem
        lines = p.read_text(encoding='utf-8', errors='replace').splitlines()
        render(title, lines, OUT / (p.stem + '.png'))
    print('done')


if __name__ == '__main__':
    main()
