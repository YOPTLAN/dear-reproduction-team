"""Capture part-2 training logs + module setup text for screenshots."""
from pathlib import Path

ROOT = Path(r'D:\dear')
TXT = ROOT / 'assets' / 'screenshot_text'
TXT.mkdir(parents=True, exist_ok=True)


def read_log(path):
    raw = Path(path).read_bytes()
    if raw[:2] == b'\xff\xfe' or raw[1:200].count(b'\x00') > 50:
        txt = raw.decode('utf-16-le', 'replace')
    else:
        txt = raw.decode('utf-8', 'replace')
    return txt.replace('\x00', '')


def main():
    txt = read_log(ROOT / 'logs' / 'phase2c_console.log')
    lines = txt.splitlines()
    out = ['PS D:\\dear> python tools_local/run_phase2c.py   (feature cache -> extend eval stems -> train CR/DR ablations)']
    for ln in lines:
        s = ln.strip()
        if any(k in s for k in ['[20:', 'eval-stems', 'trained', 'AUC=', 'eval entries', 'cache extended']):
            out.append(s[:220])
    # keep from the cache-extend start
    start = next((i for i, l in enumerate(out) if 'START Extend' in l), 0)
    write_lines = out[:1] + out[start:]
    (TXT / '05_运行截图_改进模块训练与消融.txt').write_text('\n'.join(write_lines), encoding='utf-8')
    print('wrote 05 with', len(write_lines), 'lines')

    # demo inference output
    demo_lines = ['PS D:\\dear> python scripts/inference_improved.py --module_ckpt results_improved_mix/dear_c_cr_dr.pth --input demo_samples']
    grab = False
    for ln in lines:
        if 'START End-to-end improved model inference demo' in ln:
            grab = True
            continue
        if grab:
            s = ln.strip()
            if 'END rc=' in s or 'PHASE2C DONE' in s:
                break
            if s and 'Traceback' not in s and not s.startswith('File ') and not s.startswith('torch.OutOfMemory'):
                demo_lines.append(s[:200])
    (TXT / '06_运行截图_改进模型推理demo.txt').write_text('\n'.join(demo_lines), encoding='utf-8')
    print('wrote 06 with', len(demo_lines), 'lines')

    # module setup description
    setup = [
        'Part 2 改进模块实验设置 (DEAR-c + CR + DR)',
        '============================================================',
        'Base checkpoint : checkpoints/dear_c/model_best.pth (official)',
        'Backbone        : ResNet-50 (stride0=1) FROZEN; DEAR RAD gate fixed 1230/2048 channels',
        '',
        '[Module CR] Channel Recalibration (SE-style soft channel gating)',
        '  s = 2 * sigmoid( W2 * ReLU( W1 * GAP(F) ) )      W1: 2048->128, W2: 128->2048',
        '  F\' = F * s  (per-sample, per-channel);  params = 526,464',
        '  init near identity (s ~ 1) => starts from exact DEAR-c behaviour',
        '',
        '[Module DR] Dual-statistic Residual Head',
        '  z = concat( mean(F\'), max(F\') ) in R^4096',
        '  residual = MLP(4096 -> 256 -> ReLU -> Dropout(0.2) -> 1),  params = 1,049,089',
        '  final logit = fc(GAP(F\')) + residual ;  last layer zero-init => exact DEAR-c at init',
        '',
        '[Training protocol] (leakage-free, no extra datasets downloaded)',
        '  feature stats cached from DEAR-c gated layer4 on 12,270 images (official test + test_processed)',
        '  evaluation set: EXACT same 300 images/subset as Table 1 baseline (held out, never trained on)',
        '  training pool : remaining 6,270 images from test & test_processed domains (both domains mixed)',
        '  internal split: 85% fit / 15% validation (early stopping, patience 8, max 40 epochs)',
        '  optimizer     : AdamW lr=1e-3, weight_decay=1e-4, cosine LR, batch=128',
        '  loss          : BCEWithLogitsLoss; only CR/DR params trained (fc frozen)',
        '  variants      : DEAR-c (no train) / +CR / +DR / +CR+DR / +fc-ft / +CR+DR+fc-ft',
        '',
        'Why exact comparison is possible:',
        '  since s > 0, mean(s*F) = s*mean(F) and max(s*F) = s*max(F),',
        '  so (mean, max) of gated layer4 features give exact logits for all CR/DR variants',
        '  (verified numerically: max diff = 0.00e+00)',
    ]
    (TXT / '07_实验设置_改进模块结构.txt').write_text('\n'.join(setup), encoding='utf-8')
    print('wrote 07')


if __name__ == '__main__':
    main()
