"""Compute per-generator metrics from logit CSVs and build comparison tables (JSON + XLSX + PNG).

Cell format mimics the assignment's sample:
  baseline_col = value
  col_i (>0)   = value (+delta_vs_col0 / +delta_vs_prev)  for positive improvements like AUC/F.Acc
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import average_precision_score, roc_auc_score
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

FAKE_TYPES = ['sd', 'Midjourney', 'kandinsky', 'playground', 'pixelart',
              'lcm', 'flux', 'wuerstchen', 'amused']


def metrics_for(real_csv, fake_csv):
    real_scores = pd.read_csv(real_csv)['logit'].values
    fake_scores = pd.read_csv(fake_csv)['logit'].values
    y_true = np.concatenate([np.zeros(len(real_scores)), np.ones(len(fake_scores))])
    y_scores = np.concatenate([real_scores, fake_scores])
    ap = average_precision_score(y_true, y_scores) * 100
    auc = roc_auc_score(y_true, y_scores) * 100
    real_acc = (real_scores < 0).mean() * 100
    fake_acc = (fake_scores > 0).mean() * 100
    acc = (real_acc + fake_acc) / 2
    return {'ap': ap, 'auc': auc, 'acc': acc, 'real_acc': real_acc, 'fake_acc': fake_acc,
            'n_real': len(real_scores), 'n_fake': len(fake_scores)}


def fmt_cell(val, d0=None, dprev=None, signed=True):
    if d0 is None:
        return f"{val:.2f}"
    if abs(d0) < 0.005:
        d0s = "0.00"
    else:
        d0s = f"{d0:+.2f}"
    dps = f"{dprev:+.2f}" if abs(dprev) >= 0.005 else "0.00"
    return f"{val:.2f} ({d0s} / {dps})"


def render_png(headers, rows, out_png, title):
    # find a CJK-capable font
    font_candidates = [r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf", r"C:\Windows\Fonts\simsun.ttc"]
    fpath = next((p for p in font_candidates if os.path.exists(p)), None)
    font_h = ImageFont.truetype(fpath, 24) if fpath else ImageFont.load_default()
    font = ImageFont.truetype(fpath, 22) if fpath else ImageFont.load_default()
    font_b = ImageFont.truetype(fpath, 22) if fpath else ImageFont.load_default()

    cols = len(headers)
    col_w = []
    probe_im = Image.new('RGB', (100, 100))
    dr = ImageDraw.Draw(probe_im)
    for j in range(cols):
        max_tw = dr.textlength(headers[j], font=font_b)
        for row in rows:
            tw = dr.textlength(str(row[j]), font=font)
            if tw > max_tw:
                max_tw = tw
        col_w.append(max(int(max_tw) + 44, 140 if j == 0 else 220))
    row_h = 46
    title_h = 64
    tw_title = dr.textlength(title, font=font_h)
    W = max(sum(col_w) + 40, int(tw_title) + 80)
    H = title_h + (len(rows) + 1) * row_h + 30
    im = Image.new('RGB', (W, H), 'white')
    dr = ImageDraw.Draw(im)

    # title
    tw = dr.textlength(title, font=font_h)
    dr.text(((W - tw) / 2, 16), title, fill='black', font=font_h)

    # header fill
    x0, y0 = 20, title_h
    dr.rectangle([x0, y0, x0 + sum(col_w), y0 + row_h], fill=(226, 239, 218))
    for j, h in enumerate(headers):
        xx = x0 + sum(col_w[:j])
        tw = dr.textlength(h, font=font_b)
        dr.text((xx + (col_w[j] - tw) / 2, y0 + 10), h, fill='black', font=font_b)

    for i, row in enumerate(rows):
        yy = y0 + (i + 1) * row_h
        if i == len(rows) - 1:
            dr.rectangle([x0, yy, x0 + sum(col_w), yy + row_h], fill=(255, 242, 204))
        elif i % 2 == 1:
            dr.rectangle([x0, yy, x0 + sum(col_w), yy + row_h], fill=(247, 247, 247))
        for j, cell in enumerate(row):
            xx = x0 + sum(col_w[:j])
            f = font_b if i == len(rows) - 1 else font
            tw = dr.textlength(str(cell), font=f)
            dr.text((xx + (col_w[j] - tw) / 2, yy + 10), str(cell), fill='black', font=f)

    # grid
    for r in range(len(rows) + 2):
        yy = y0 + r * row_h
        dr.line([(x0, yy), (x0 + sum(col_w), yy)], fill=(150, 150, 150), width=1)
    cx = x0
    for j in range(cols + 1):
        dr.line([(cx, y0), (cx, y0 + (len(rows) + 1) * row_h)], fill=(150, 150, 150), width=1)
        if j < cols:
            cx += col_w[j]
    im.save(out_png)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results_dir', default=r'D:\dear\results')
    ap.add_argument('--methods', nargs='+', required=True)
    ap.add_argument('--labels', nargs='+', default=None)
    ap.add_argument('--test_dirs', nargs='+', default=['test', 'test_processed'])
    ap.add_argument('--out_dir', default=r'D:\dear\results\tables')
    args = ap.parse_args()

    labels = args.labels or args.methods
    os.makedirs(args.out_dir, exist_ok=True)

    # 1) Compute and save JSON metrics next to fake CSVs (official eval.py format)
    all_res = {}  # res[method][test_dir][gen] = metrics dict
    for m in args.methods:
        all_res[m] = {}
        for td in args.test_dirs:
            all_res[m][td] = {}
            for gen in FAKE_TYPES:
                real_csv = Path(args.results_dir) / m / td / 'real' / 'redcaps.csv'
                fake_csv = Path(args.results_dir) / m / td / 'fake' / f'{gen}.csv'
                if not real_csv.exists() or not fake_csv.exists():
                    continue
                r = metrics_for(real_csv, fake_csv)
                all_res[m][td][gen] = r
                json.dump({k: v for k, v in r.items() if k not in ('n_real', 'n_fake')},
                          open(fake_csv.parent / f'{gen}.json', 'w'), indent=2)

    # Save aggregate JSON
    agg_path = Path(args.out_dir) / 'summary_metrics.json'
    agg_path.write_text(json.dumps(all_res, indent=2), encoding='utf-8')

    wb = Workbook()
    wb.remove(wb.active)
    thin = Side(style='thin', color='999999')
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    center = Alignment(horizontal='center', vertical='center')

    # Build tables per test_dir and metric
    metric_names = [('auc', 'AUC'), ('fake_acc', 'F.Acc'), ('real_acc', 'R.Acc'), ('acc', 'Acc')]
    for td in args.test_dirs:
        # Console overview
        print(f"\n================ {td.upper()} (avg over {len(FAKE_TYPES)} generators) ================")
        print(f"{'Method':<22}{'AUC':>8}{'Acc':>8}{'R.Acc':>8}{'F.Acc':>8}")
        print("-" * 54)
        for m in args.methods:
            gens_present = [g for g in FAKE_TYPES if g in all_res[m].get(td, {})]
            if not gens_present:
                continue
            avg = {k: np.mean([all_res[m][td][g][k] for g in gens_present]) for k in ('auc', 'acc', 'real_acc', 'fake_acc')}
            print(f"{m:<22}{avg['auc']:>8.2f}{avg['acc']:>8.2f}{avg['real_acc']:>8.2f}{avg['fake_acc']:>8.2f}")

        tag = 'orig' if td == 'test' else ('proc' if td == 'test_processed' else td[:8])
        for mkey, mname in metric_names:
            sheet_name = f"{tag}_{mname}"[:31]
            ws = wb.create_sheet(sheet_name)
            headers = ['生成器 \\ 方法'] + labels
            ws.append(headers)
            for g in FAKE_TYPES:
                row_vals = [all_res[m].get(td, {}).get(g, {}).get(mkey) for m in args.methods]
                if any(v is None for v in row_vals):
                    continue
                line = [g]
                for j, v in enumerate(row_vals):
                    if j == 0:
                        line.append(f"{v:.2f}")
                    else:
                        line.append(fmt_cell(v, v - row_vals[0], v - row_vals[j - 1]))
                ws.append(line)
            # average row
            avg_vals = [np.mean([all_res[m][td][g][mkey] for g in FAKE_TYPES if g in all_res[m].get(td, {})])
                        for m in args.methods]
            line = ['平均 (Avg)']
            for j, v in enumerate(avg_vals):
                if j == 0:
                    line.append(f"{v:.2f}")
                else:
                    line.append(fmt_cell(v, v - avg_vals[0], v - avg_vals[j - 1]))
            ws.append(line)

            for row in ws.iter_rows():
                for c in row:
                    c.alignment = center
                    c.border = border
            for c in ws[1]:
                c.font = Font(bold=True)
                c.fill = PatternFill(start_color='E2EFDA', end_color='E2EFDA', fill_type='solid')
            for c in ws[ws.max_row]:
                c.font = Font(bold=True)
                c.fill = PatternFill(start_color='FFF2CC', end_color='FFF2CC', fill_type='solid')
            ws.column_dimensions['A'].width = 18
            for col in ws.columns:
                letter = col[0].column_letter
                if letter != 'A':
                    ws.column_dimensions[letter].width = 28

            png_rows = []
            for r in ws.iter_rows(min_row=2, values_only=True):
                png_rows.append(list(r))
            render_png(headers, png_rows, str(Path(args.out_dir) / f'{sheet_name}.png'),
                       f'{td} - {mname} (avg of 9 generators at bottom)')

    wb.save(Path(args.out_dir) / 'comparison_tables.xlsx')
    print(f"\nSaved Excel and PNG tables to {args.out_dir}")


if __name__ == '__main__':
    main()
