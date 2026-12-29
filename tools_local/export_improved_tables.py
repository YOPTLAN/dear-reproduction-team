"""Export Part 2 ablation results JSON into assignment-style Excel and PNG comparison tables."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

from summarize_tables import render_png, FAKE_TYPES


def fmt_cell(v, d0, dp):
    s0 = "0.00" if abs(d0) < 0.005 else f"{d0:+.2f}"
    sp = "0.00" if abs(dp) < 0.005 else f"{dp:+.2f}"
    return f"{v:.2f} ({s0} / {sp})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--json_path', default=r'D:\dear\results_improved\ablation_results.json')
    ap.add_argument('--methods', nargs='+', default=['dear_c', 'dear_c_cr', 'dear_c_dr', 'dear_c_cr_dr'])
    ap.add_argument('--labels', nargs='+', default=['DEAR-c', 'DEAR-c + CR', 'DEAR-c + DR', 'DEAR-c + CR + DR'])
    ap.add_argument('--include_corvi', action='store_true', help='Prepend original Corvi column from results/')
    ap.add_argument('--corvi_json', default=r'D:\dear\results\tables\summary_metrics.json')
    ap.add_argument('--out_dir', default=r'D:\dear\results_improved\tables')
    args = ap.parse_args()

    data = json.load(open(args.json_path, encoding='utf-8'))
    corvi_all = json.load(open(args.corvi_json, encoding='utf-8'))['corvi'] if args.include_corvi and os.path.exists(args.corvi_json) else None

    os.makedirs(args.out_dir, exist_ok=True)
    wb = Workbook()
    wb.remove(wb.active)
    thin = Side(style='thin', color='999999')
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    center = Alignment(horizontal='center', vertical='center')

    for dom in ['test', 'test_processed']:
        tag = 'orig' if dom == 'test' else 'proc'
        for mkey, mname in [('auc', 'AUC'), ('fake_acc', 'F.Acc'), ('real_acc', 'R.Acc'), ('acc', 'Acc')]:
            if corvi_all is not None:
                headers = ['生成器 \\ 方法', '原版 Corvi'] + list(args.labels)
            else:
                headers = ['生成器 \\ 方法'] + list(args.labels)

            ws = wb.create_sheet(f"{tag}_{mname}"[:31])
            ws.append(headers)
            png_rows = []

            for g in FAKE_TYPES:
                vals = []
                if corvi_all is not None and g in corvi_all.get(dom, {}):
                    vals.append(corvi_all[dom][g][mkey])
                for m in args.methods:
                    v = data.get(m, {}).get(dom, {}).get('per_gen', {}).get(g, {}).get(mkey)
                    vals.append(v)
                if any(v is None for v in vals):
                    continue
                row = [g]
                base = vals[0]
                prev = vals[0]
                for j, v in enumerate(vals):
                    if j == 0:
                        row.append(f"{v:.2f}")
                    else:
                        row.append(fmt_cell(v, v - base, v - prev))
                    prev = v
                ws.append(row)
                png_rows.append(row)

            # average row
            vals = []
            if corvi_all is not None:
                vals.append(corvi_all.get(dom, {}).get('avg', {}).get(mkey) if corvi_all.get(dom, {}).get('avg') else np.mean([v[mkey] for v in corvi_all[dom].values()]))
            for m in args.methods:
                a = data.get(m, {}).get(dom, {}).get('avg', {})
                vals.append(a.get(mkey) if a else None)
            if not any(v is None for v in vals):
                row = ['平均 (Avg)']
                base = vals[0]
                prev = vals[0]
                for j, v in enumerate(vals):
                    if j == 0:
                        row.append(f"{v:.2f}")
                    else:
                        row.append(fmt_cell(v, v - base, v - prev))
                    prev = v
                ws.append(row)
                png_rows.append(row)

            for r in ws.iter_rows():
                for c in r:
                    c.alignment = center
                    c.border = border
            for c in ws[1]:
                c.font = Font(bold=True)
                c.fill = PatternFill(start_color='E2EFDA', end_color='E2EFDA', fill_type='solid')
            for c in ws[ws.max_row]:
                c.font = Font(bold=True)
                c.fill = PatternFill(start_color='FFF2CC', end_color='FFF2CC', fill_type='solid')
            ws.column_dimensions['A'].width = 18
            for col_letter in [chr(ord('B') + i) for i in range(len(headers) - 1)]:
                ws.column_dimensions[col_letter].width = 28

            render_png(headers, png_rows, str(Path(args.out_dir) / f"{ws.title}.png"),
                       f"{dom} - {mname} (avg of 9 generators at bottom)")
            print(f"Saved sheet/table {ws.title} ({len(png_rows)} rows)")

    out_xlsx = Path(args.out_dir) / 'comparison_tables_improved.xlsx'
    wb.save(out_xlsx)
    print('Saved workbook', out_xlsx)


if __name__ == '__main__':
    main()
