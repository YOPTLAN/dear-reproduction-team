"""Run baseline evaluation for corvi and dear_c with OOM-safe amp inference + summary tables."""
import os
import subprocess
import sys
import time

PY = r'D:\dear\.venv\Scripts\python.exe'
ROOT = r'D:\dear'
LOGDIR = os.path.join(ROOT, 'logs')
os.makedirs(LOGDIR, exist_ok=True)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(cmd, desc):
    log("START " + desc)
    t0 = time.time()
    r = subprocess.run(cmd, cwd=ROOT)
    log(f"END rc={r.returncode} ({time.time()-t0:.1f}s) {desc}")
    return r.returncode == 0


def main():
    max_images = sys.argv[1] if len(sys.argv) > 1 else '300'
    batch = sys.argv[2] if len(sys.argv) > 2 else '8'
    amp = '--amp' if (len(sys.argv) <= 3 or sys.argv[3] != 'fp32') else ''
    out_dir = os.path.join(ROOT, 'results_amp' if amp else 'results')
    for model in ('corvi', 'dear_c'):
        cmd = [PY, '-u', 'tools_local/fast_inference.py', '--model', model,
               '--data_root', os.path.join(ROOT, 'data'),
               '--results_dir', out_dir,
               '--test_dirnames', 'test', 'test_processed',
               '--max_images', max_images, '--sample_seed', '0', '--batch_size', batch,
               '--skip_existing']
        if amp:
            cmd.append('--amp')
        run(cmd, f'inference {model} (max_images={max_images}, amp={bool(amp)})')
    run([PY, 'tools_local/summarize_tables.py', '--results_dir', out_dir,
         '--methods', 'corvi', 'dear_c', '--labels', '原版 Corvi', 'DEAR-c',
         '--test_dirs', 'test', 'test_processed',
         '--out_dir', os.path.join(out_dir, 'tables')], 'summarize tables')
    run([PY, 'scripts/analyze_results.py', '--results_dir', out_dir, '--methods', 'corvi', 'dear_c',
         '--test_dirs', 'test', 'test_processed', '--per_generator'], 'official analyze_results')
    log("EVAL FINISHED")


if __name__ == '__main__':
    main()
