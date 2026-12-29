# DEAR 复现与改进（团队项目仓库）

本仓库是团队对 ICML 2026 论文 **《Dissect and Prune: Enhancing Robustness in AI-Generated Image Detection》（DEAR）** 的复现与改进项目。

- 官方代码：<https://github.com/anti-fake/dear> ｜ 官方原版 README 保留在 [`README_official.md`](README_official.md)
- 仓库地址：<https://github.com/YOPTLAN/dear-reproduction-team>（队友拉取：git clone https://github.com/YOPTLAN/dear-reproduction-team.git）
- 报告文档：`docs_submission/`（Word / PDF 报告、代码展示文档、结果汇总、答辩注意事项）
- **已内置**：改进模块训练好的小型权重（每个仅几 MB，位于 `results_improved_mix/`）和 10 张演示图（`demo_samples/`）——队友 clone 后**只需下载官方 DEAR-c 基座权重（94 MB）即可立刻跑改进模型 demo，无需下载 30 GB 数据集**。

---

## 1. 核心结果

评估条件：官方权重，每子集抽 300 张（seed=0，test 与 test_processed 同 stem），fp16 AMP；指标定义同官方 `scripts/eval.py`。

| 方法 | 测试集 | AUC | R.Acc | F.Acc | Acc |
|---|---|---:|---:|---:|---:|
| 原版 Corvi | test 原图 | 98.40 | 99.33 | 86.59 | 92.96 |
| DEAR-c | test 原图 | 99.97 | 96.33 | 99.96 | 98.15 |
| 原版 Corvi | test_processed | 78.51 | 96.00 | 46.78 | 71.39 |
| DEAR-c | test_processed | 91.76 | 76.33 | 90.26 | 83.30 |
| **DEAR-c + CR + DR（本文）** | **test_processed** | **97.51** | **90.33** | **92.26** | **91.30** |
| **DEAR-c + CR + DR（本文）** | **test** | **99.99** | **95.67** | **100.00** | **97.83** |

- 任务一复现结果与论文 Table 1 差距 ≤ 约 1.5 个点，复现了“预测不对称”现象。
- 任务二新增模块：**CR（通道软重标定）** 与 **DR（均值-极值双统计残差头）**；推荐组合 CR+DR 后处理 AUC +5.75、Acc +8.00、R.Acc +14.00、F.Acc +2.00。

---

## 2. 仓库目录说明

```
.
├── README.md / README_official.md / LICENSE
├── requirements.txt / setup.py
├── dear/                      # 官方 dear 包 + 新增模块
│   └── detector/
│       ├── corvi_mask_gated_detector.py   # 官方 DEAR-c（RAD、双侧门控、冻结主干）
│       ├── improved_modules.py            # 新增：CR、DR、ImprovedHeadStack
│       └── improved_detector.py           # 新增：ImprovedDearDetector（端到端加载）
├── scripts/                   # 官方脚本 + inference_improved.py
├── pipelines/  configs/  docs/
├── tools_local/               # 快速推理、特征缓存、消融训练、结果表格导出脚本
├── results_improved_mix/      # 主实验：ablation_results.json + 各变体模块权重 .pth + tables/
├── results_improved_proc/     # 补充实验（仅后处理域训练）
├── results_amp/               # 任务一基线 logits CSV 与汇总表
├── demo_samples/              # 10 张演示图（5 真 5 假，可直接跑 demo）
├── eval_stems.json            # 评估集 stem 清单
└── docs_submission/           # 报告 docx/pdf、代码展示与流程 docx/pdf、答辩注意事项
└── assets/                    # 论文主图、实验设置/运行截图、结构示意图
```

> 体积原因未入库（已写入 `.gitignore`）：`checkpoints/`（官方 94MB 基座权重）、`data/`（30GB 测试集）、`feature_cache_dear_c.pt`（约 198MB 特征缓存）。下面给出获取方式。

---

## 3. 环境搭建

- 推荐 Python **3.12**（不要用 3.14）；GPU 若为 RTX 50 系（sm_120）需 **PyTorch cu128**（本机用 torch 2.8.0+cu128）。
- 固定 `numpy==1.26.4` 兼容 `albumentations==1.3.1`。

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
pip install -e .
pip install numpy==1.26.4 pandas scipy scikit-learn opencv-python-headless Pillow tqdm \
            albumentations==1.3.1 hydra-core omegaconf wandb "huggingface_hub<1.0"
```

## 4. 五分钟跑通 demo（队友上手）

1. 下载官方 DEAR-c 权重（94 MB）到 `checkpoints/dear_c/model_best.pth`：

```bash
# 国内直连可用 hf-mirror；海外可直接用 huggingface.co
mkdir -p checkpoints/dear_c
curl -L -o checkpoints/dear_c/model_best.pth \
  https://hf-mirror.com/k-aisi-anti-deepfake/dear-checkpoints/resolve/main/dear_c/model_best.pth
# 需要原版 Corvi 权重做对照时同理下载 corvi/model_best.pth 到 checkpoints/corvi/
```

2. 运行 demo（仓库已自带改进模块权重和 10 张演示图）：

```bash
# 原版 DEAR-c demo
python scripts/inference.py --model dear_c --input demo_samples

# 改进模型 DEAR-c + CR + DR demo
python scripts/inference_improved.py \
  --module_ckpt results_improved_mix/dear_c_cr_dr.pth \
  --name "DEAR-c + CR + DR" --input demo_samples
```

预期：10 张图（5 真 5 假）全部判对。

## 5. 完整复现（需要下载 30GB 官方测试集）

```bash
# 下载 LDMFakeDetect data.tar.gz（30.4GB，建议 aria2 -x 16 多线程）
curl -L -o data.tar.gz \
  https://hf-mirror.com/datasets/AniSundar18/LDMFakeDetect/resolve/main/data.tar.gz

# 解压：dataset/images -> data/test；dataset/with_postprocessing -> data/test_processed
python tools_local/extract_dataset.py data.tar.gz

# 任务一：基线推理与指标表
python tools_local/fast_inference.py --model corvi --data_root ./data --results_dir ./results_amp \
  --test_dirnames test test_processed --max_images 300 --sample_seed 0 --batch_size 8 --amp --skip_existing
python tools_local/fast_inference.py --model dear_c --data_root ./data --results_dir ./results_amp \
  --test_dirnames test test_processed --max_images 300 --sample_seed 0 --batch_size 8 --amp --skip_existing
python tools_local/summarize_tables.py --results_dir ./results_amp --methods corvi dear_c \
  --labels "Corvi" DEAR-c --test_dirs test test_processed

# 任务二：缓存特征 -> 训练消融 -> 导出表格
python tools_local/cache_features.py --max_per_cat 600 --batch_size 8 --amp --out feature_cache_dear_c.pt
python tools_local/build_eval_stems.py
python tools_local/extend_cache.py
python tools_local/train_improved.py --cache feature_cache_dear_c.pt --eval_stems_json eval_stems.json \
  --out_dir results_improved_mix --train_domains test,test_processed \
  --epochs 40 --lr 1e-3 --patience 8 --train_fc_variants
```

## 6. 团队协作约定（建议）

- 大文件（数据集、官方权重、`.venv`、特征缓存）**不要提交到 Git**（已在 `.gitignore` 排除）；队友各自按第 4/5 节下载。
- 分支开发：每人一个分支（如 `feat/module-x`、`docs/report`），合并前开 Pull Request，避免直接推 `main`。
- 训练好的小模块权重（几 MB 的 `.pth`）可提交到对应 `results_*` 目录，方便其他人复现你的结果。

## 7. AI 使用说明

本项目使用了 AI Agent（DeepSeek Harness）辅助完成代码调试、实验运行与文档整理；实验数据均来自本机实际运行，最终内容由团队核对。

## 8. 引用

```bibtex
@inproceedings{kim2026dissect,
  title     = {Dissect and Prune: Enhancing Robustness in AI-Generated Image Detection},
  author    = {Kim, Dahye and Choi, Jaehyun and Seong, Hyun Seok and Kim, Seongho and Lee, Donghun and Yi, Sungwon and Choi, Jang-Ho},
  booktitle = {Proceedings of the Forty-third International Conference on Machine Learning},
  year      = {2026},
  url       = {https://arxiv.org/abs/2606.10309}
}
```
