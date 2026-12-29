"""Train CR / DR modules on cached DEAR-c features and evaluate ablations.

Leakage-free protocol:
  - Stems (image filenames without extension) with crc32(stem)%100 < 50 are 'trainval'.
  - Stems with crc32(stem)%100 >= 50 are 'test' (never seen in training or model selection).
  - Within 'trainval', 85% of samples form 'fit' and 15% form 'val' (stratified by label) for early stopping.
  - Evaluation is reported on held-out 'test' stems for both 'test' (original) and
    'test_processed' (post-processed) domains, computed per generator and averaged over 9 generators
    using DEAR's official metric definitions (threshold logit > 0).
"""
import argparse
import copy
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score

from dear.detector.corvi_mask_gated_detector import CorviMaskGatedDetector
from dear.detector.improved_modules import ImprovedHeadStack

FAKE_GENS = ['sd', 'Midjourney', 'kandinsky', 'playground', 'pixelart',
             'lcm', 'flux', 'wuerstchen', 'amused']


def compute_domain_metrics(logits, labels, cats):
    per_gen = {}
    for g in FAKE_GENS:
        r_mask = (labels == 0)
        f_mask = (labels == 1) & (cats == g)
        if f_mask.sum() == 0 or r_mask.sum() == 0:
            continue
        rs = logits[r_mask]
        fs = logits[f_mask]
        yt = np.concatenate([np.zeros(len(rs)), np.ones(len(fs))])
        ys = np.concatenate([rs, fs])
        auc = roc_auc_score(yt, ys) * 100
        real_acc = (rs < 0).mean() * 100
        fake_acc = (fs > 0).mean() * 100
        per_gen[g] = {'auc': float(auc), 'real_acc': float(real_acc), 'fake_acc': float(fake_acc),
                      'acc': float((real_acc + fake_acc) / 2), 'n_real': int(len(rs)), 'n_fake': int(len(fs))}
    avg = {k: float(np.mean([v[k] for v in per_gen.values()])) for k in ('auc', 'acc', 'real_acc', 'fake_acc')} if per_gen else {}
    return per_gen, avg


def select_indices(cache, dataset_name, splits):
    ds = np.array(cache['dataset'])
    sp = np.array(cache['split'])
    cats = np.array(cache['category'])
    labels = np.array(cache['label'])
    mask = (ds == dataset_name) & np.isin(sp, list(splits))
    return np.where(mask)[0]


def run_training(args):
    torch.cuda.set_per_process_memory_fraction(0.80)
    device = 'cuda'
    det = CorviMaskGatedDetector(device=device)
    det.load(args.ckpt)
    det.eval()
    fc = det.model.backbone.fc
    fc_w = fc.weight.detach().reshape(1, -1).cpu()
    fc_b = fc.bias.detach().reshape(1).cpu()

    cache = torch.load(args.cache, weights_only=False)
    # Split indices by domain: train on BOTH original & post-processed training-half images?
    # Domain choices configurable: default 'trainval' from both test and test_processed domains (both disjoint by stem from test half)
    tr_domains = args.train_domains.split(',')
    ds_arr = np.array(cache['dataset'])
    sp_arr = np.array(cache['split'])
    y_all = cache['label'].numpy()

    ev_keys = None
    in_eval = None
    if getattr(args, 'eval_stems_json', None):
        ev = json.load(open(args.eval_stems_json))
        ev_keys = set()
        for dom, cats in ev.items():
            for cat, stems in cats.items():
                for s in stems:
                    ev_keys.add((dom, cat, s))
        cats_arr0 = np.array(cache['category'])
        stems_arr0 = np.array(cache['stem'])
        in_eval = np.array([(d, c, s) in ev_keys for d, c, s in zip(ds_arr, cats_arr0, stems_arr0)])
        fit_mask = np.isin(ds_arr, tr_domains) & (~in_eval)
        print(f'eval-stems mode: eval entries in cache = {int(in_eval.sum())}, training pool = {int(fit_mask.sum())}', flush=True)
    else:
        fit_mask = np.isin(ds_arr, tr_domains) & (sp_arr == 'trainval')
    fit_all = np.where(fit_mask)[0]
    rng = np.random.RandomState(42)
    # stratified 85/15 split on fit_all
    fit_idx, val_idx = [], []
    for cls in (0, 1):
        idx_cls = fit_all[y_all[fit_all] == cls]
        idx_cls = rng.permutation(idx_cls)
        cut = int(len(idx_cls) * 0.85)
        fit_idx.extend(idx_cls[:cut].tolist())
        val_idx.extend(idx_cls[cut:].tolist())
    fit_idx = np.array(fit_idx)
    val_idx = np.array(val_idx)

    mean_cpu = cache['mean']
    max_cpu = cache['max']
    y_cpu = cache['label'].float()

    # baseline val metrics (DEAR-c unchanged head)
    results = {}
    variants = [
        ('dear_c', False, False, False),
        ('dear_c_cr', True, False, False),
        ('dear_c_dr', False, True, False),
        ('dear_c_cr_dr', True, True, False),
    ]
    if args.train_fc_variants:
        variants.append(('dear_c_ft', False, False, True))
        variants.append(('dear_c_cr_dr_ft', True, True, True))

    os.makedirs(args.out_dir, exist_ok=True)

    for name, use_cr, use_dr, train_fc in variants:
        t0 = time.time()
        torch.manual_seed(42)
        model = ImprovedHeadStack(mean_cpu.shape[1], use_cr=use_cr, use_dr=use_dr, train_fc=train_fc,
                                  hidden=args.hidden, dropout=args.dropout).to(device)
        with torch.no_grad():
            model.lin_weight.copy_(fc_w.to(device))
            model.lin_bias.copy_(fc_b.to(device))
        model.snapshot_anchor()

        if name == 'dear_c':
            # pure baseline, no training
            pass
        else:
            params = [p for p in model.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
            bce = nn.BCEWithLogitsLoss()
            best_val_score = -1e9
            best_state = None
            patience = 0

            fit_t = torch.tensor(fit_idx, dtype=torch.long)
            val_t = torch.tensor(val_idx, dtype=torch.long)

            for ep in range(args.epochs):
                model.train()
                perm = torch.randperm(len(fit_t))
                ep_loss = 0.0
                nb = 0
                for i in range(0, len(perm), args.batch_size):
                    bidx = fit_t[perm[i:i + args.batch_size]]
                    bm = mean_cpu[bidx].to(device)
                    bx = max_cpu[bidx].to(device)
                    by = y_cpu[bidx].to(device)
                    # feature noise augmentation for robustness
                    if args.feat_noise > 0:
                        bm = bm + args.feat_noise * torch.randn_like(bm)
                        bx = bx + args.feat_noise * torch.randn_like(bx)
                    logits = model.forward_from_stats(bm, bx)
                    loss = bce(logits, by)
                    if args.l2_anchor > 0 and train_fc:
                        loss = loss + args.l2_anchor * model.l2_anchor_loss()
                    # regularize DR residual magnitude mildly so correction stays conservative
                    if use_dr:
                        # no extra penalty needed beyond weight decay + early stopping
                        pass
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    ep_loss += loss.item()
                    nb += 1
                sched.step()

                model.eval()
                with torch.no_grad():
                    val_logits = []
                    for i in range(0, len(val_t), 2048):
                        vi = val_t[i:i + 2048]
                        val_logits.append(model.forward_from_stats(mean_cpu[vi].to(device), max_cpu[vi].to(device)).cpu())
                    vl = torch.cat(val_logits).numpy()
                v_sub = val_t.numpy()
                r_m = y_all[v_sub] == 0
                f_m = y_all[v_sub] == 1
                v_auc = roc_auc_score(y_all[v_sub], vl) * 100
                v_facc = (vl[f_m] > 0).mean() * 100
                v_racc = (vl[r_m] < 0).mean() * 100
                # selection score: emphasize post-processed fake recall + balanced accuracy
                v_score = (v_auc + v_facc + v_racc) / 3.0
                if v_score > best_val_score + 1e-3:
                    best_val_score = v_score
                    best_state = copy.deepcopy(model.state_dict())
                    patience = 0
                    best_ep = ep
                else:
                    patience += 1
                    if patience >= args.patience:
                        break
            if best_state is not None:
                model.load_state_dict(best_state)
            print(f'[{name}] trained {ep+1} epochs ({time.time()-t0:.1f}s), best val score={best_val_score:.2f} (ep {best_ep})', flush=True)

        model.eval()
        model_out = {}
        with torch.no_grad():
            for dom in ['test', 'test_processed']:
                if ev_keys is not None:
                    idx = np.where((ds_arr == dom) & in_eval)[0]
                else:
                    idx = select_indices(cache, dom, ['test'])
                if len(idx) == 0:
                    continue
                logits_list = []
                for i in range(0, len(idx), 2048):
                    ii = idx[i:i + 2048]
                    logits_list.append(model.forward_from_stats(mean_cpu[ii].to(device), max_cpu[ii].to(device)).cpu())
                lg = torch.cat(logits_list).numpy()
                y_sub = y_all[idx]
                c_sub = np.array(cache['category'])[idx]
                per_gen, avg = compute_domain_metrics(lg, y_sub, c_sub)
                model_out[dom] = {'per_gen': per_gen, 'avg': avg, 'n_real': int((y_sub == 0).sum()),
                                  'n_fake': int((y_sub == 1).sum())}
        results[name] = model_out
        for dom in ['test', 'test_processed']:
            a = model_out[dom]['avg']
            if a:
                print(f"  {name:<16} {dom:<15} AUC={a['auc']:.2f} Acc={a['acc']:.2f} R.Acc={a['real_acc']:.2f} F.Acc={a['fake_acc']:.2f} (n={model_out[dom]['n_real']}+{model_out[dom]['n_fake']})", flush=True)

        model.save_ckpt(os.path.join(args.out_dir, f'{name}.pth'),
                        extra_meta={'train_domains': tr_domains, 'args': vars(args)})

    out_json = os.path.join(args.out_dir, 'ablation_results.json')
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    print(f'Saved ablation results to {out_json}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', required=True)
    ap.add_argument('--ckpt', default=r'D:\dear\checkpoints\dear_c\model_best.pth')
    ap.add_argument('--out_dir', default=r'D:\dear\results_improved')
    ap.add_argument('--train_domains', default='test_processed', help='Comma-separated domains in trainval half used for fitting')
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--batch_size', type=int, default=128)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--weight_decay', type=float, default=1e-4)
    ap.add_argument('--hidden', type=int, default=256)
    ap.add_argument('--dropout', type=float, default=0.2)
    ap.add_argument('--feat_noise', type=float, default=0.0)
    ap.add_argument('--l2_anchor', type=float, default=0.0)
    ap.add_argument('--patience', type=int, default=8)
    ap.add_argument('--train_fc_variants', action='store_true')
    ap.add_argument('--eval_stems_json', default=None, help='JSON mapping domain->category->stems: hold out these exact stems for evaluation and train on all other cached stems')
    run_training(ap.parse_args())


if __name__ == '__main__':
    main()
