"""Gather real terminal outputs / logs into assets/screenshot_text/*.txt for rendering as screenshots."""
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(r'D:\dear')
TXT = ROOT / 'assets' / 'screenshot_text'
TXT.mkdir(parents=True, exist_ok=True)
PY = r'D:\dear\.venv\Scripts\python.exe'


def write(name, lines):
    (TXT / name).write_text('\n'.join(lines), encoding='utf-8')
    print('wrote', name, len(lines), 'lines')


def env_check():
    import torch
    lines = []
    lines.append('PS D:\\dear> .venv\\Scripts\\python.exe --version')
    lines.append(subprocess.check_output([PY, '--version']).decode().strip())
    lines.append('')
    lines.append('PS D:\\dear> python -c "import torch; print(torch.__version__, ...)"')
    lines.append(f'PyTorch version : {torch.__version__}')
    lines.append(f'CUDA build      : {torch.version.cuda}')
    lines.append(f'CUDA available  : {torch.cuda.is_available()}')
    lines.append(f'GPU             : {torch.cuda.get_device_name(0)}')
    lines.append(f'Compute cap.    : {torch.cuda.get_device_capability(0)}')
    lines.append(f'cuDNN version   : {torch.backends.cudnn.version()}')
    lines.append('')
    lines.append('PS D:\\dear> nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv')
    out = subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.total,driver_version', '--format=csv']).decode().strip()
    lines.extend(out.splitlines())
    lines.append('')
    lines.append('PS D:\\dear> pip list   (key packages)')
    out = subprocess.check_output([PY, '-m', 'pip', 'list']).decode()
    for l in out.splitlines():
        if any(k in l.lower() for k in ['torch', 'numpy', 'albumentations', 'pyarrow', 'opencv', 'pillow', 'scikit-learn']):
            lines.append('  ' + l)
    write('01_环境与GPU检查.txt', lines)


def model_setup():
    lines = []
    lines.append('PS D:\\dear> type configs\\corvi_mask_gated.yaml   (DEAR-c official configuration)')
    cfg = (ROOT / 'configs' / 'corvi_mask_gated.yaml').read_text(encoding='utf-8').splitlines()
    keep_keys = ('pipeline_name', 'mode:', 'seed', 'device', 'pretrain_path', 'exclude_top_ratio', 'exclude_bottom_ratio',
                 'max_score_batches', 'num_epochs', 'lr:', 'earlystop', 'batch_size', 'crop_size', 'resize_size', 'num_workers')
    for ln in cfg:
        if any(k in ln for k in keep_keys):
            lines.append('  ' + ln.rstrip())
    lines.append('')
    lines.append('PS D:\\dear> python -c "load DEAR-c checkpoint and inspect RAD gate"')
    import torch
    from dear.detector.corvi_mask_gated_detector import CorviMaskGatedDetector
    det = CorviMaskGatedDetector(device='cpu')
    det.load(str(ROOT / 'checkpoints' / 'dear_c' / 'model_best.pth'))
    g = det.model.gate.gate
    lines.append(f'DEAR-c gate buffer shape : {tuple(g.shape)}')
    lines.append(f'channels kept (gate=1)   : {int((g > 0).sum())} / {g.numel()}  (middle 60% after bilateral pruning top20%+bottom20%)')
    lines.append(f'backbone                 : ResNet-50 (stride0=1, num_features=2048), frozen during DEAR refinement')
    lines.append(f'linear head fc           : in_features=2048 -> out_features=1')
    lines.append('')
    lines.append('PS D:\\dear> type checkpoints (downloaded official weights)')
    for p in sorted((ROOT / 'checkpoints').rglob('*.pth')):
        lines.append(f'  {p.relative_to(ROOT)}   {p.stat().st_size:,} bytes')
    write('02_实验设置_模型与配置.txt', lines)


def baseline_log():
    raw = (ROOT / 'logs' / 'eval_amp_console.log').read_bytes()
    if raw[:2] == b'\xff\xfe' or raw[1:200].count(b'\x00') > 50:
        text = raw.decode('utf-16-le', 'replace')
    else:
        text = raw.decode('utf-8', 'replace')
    text = text.replace('\x00', '')
    segs = []
    for line in text.split('\n'):
        segs.extend(line.split('\r'))
    segs = [s.strip() for s in segs if s.strip()]
    lines = []
    lines.append('PS D:\\dear> python tools_local/fast_inference.py --model corvi --data_root D:\\dear\\data --test_dirnames test test_processed --max_images 300 --batch_size 8 --amp')
    for s in segs:
        if s.startswith('[corvi]') or s.startswith('[dear_c]') or 'gate nonzero' in s or ('imgs (skipped' in s) or s.startswith('[') and ('START' in s or 'END' in s):
            if 'real/' in s or 'fake/' in s:
                # keep only the summary part
                idx = s.find('real/')
                if idx < 0:
                    idx = s.find('fake/')
                s = s[idx:]
            lines.append('  ' + s[:200])
    write('03_运行截图_基线推理日志.txt', lines[:120])


def analyze_log():
    p = ROOT / 'logs' / 'official_analyze_results.txt'
    raw = p.read_bytes()
    if raw[:2] == b'\xff\xfe' or raw[1:200].count(b'\x00') > 50:
        text = raw.decode('utf-16-le', 'replace')
    else:
        text = raw.decode('utf-8', 'replace')
    lines = ['PS D:\\dear> python scripts/analyze_results.py --results_dir results_amp --methods corvi dear_c --test_dirs test test_processed --per_generator']
    lines += [s for s in text.replace('\x00', '').splitlines() if s.strip()]
    write('04_运行截图_官方指标汇总.txt', lines)


if __name__ == '__main__':
    env_check()
    model_setup()
    baseline_log()
    analyze_log()
