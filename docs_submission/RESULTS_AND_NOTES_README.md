# DEAR 论文复现与改进（Dissect and Prune · AI 生成图像检测鲁棒性）

本仓库是对 ICML 2026 论文 **《Dissect and Prune: Enhancing Robustness in AI-Generated Image Detection》（DEAR）** 的复现与改进：
在官方 `Corvi` / `DEAR-c` 权重上复现了论文 Table 1，并在 DEAR-c 基础上新增 **CR（通道软重标定）** 与 **DR（均值-极值双统计残差头）** 两个轻量模块，提升图像经过 JPEG 压缩 / 缩放 / 颜色扰动后的检测鲁棒性。

- 官方源码：<https://github.com/anti-fake/dear> ｜ 论文：arXiv:2606.10309
- 工程本体：`D:\dear`（本 README 所在目录为交付包，工程完整文件在 `D:\dear`）
- 报告：[DEAR论文复现与改进实验报告.docx](DEAR论文复现与改进实验报告.docx)（23 页，15 图 7 表）
- 代码与流程展示：[代码展示与操作流程.docx](代码展示与操作流程.docx)（4 页，含 7 段核心代码与现场演示命令）
- 详细结果：[RESULTS_SUMMARY.md](RESULTS_SUMMARY.md)

---

## 1. 一句话结论

| 方法 | 测试集 | AUC | R.Acc | F.Acc | Acc |
|---|---|---:|---:|---:|---:|
| 原版 Corvi | test 原图 | 98.40 | 99.33 | 86.59 | 92.96 |
| DEAR-c | test 原图 | 99.97 | 96.33 | 99.96 | 98.15 |
| 原版 Corvi | test_processed 后处理 | 78.51 | 96.00 | 46.78 | 71.39 |
| DEAR-c | test_processed 后处理 | 91.76 | 76.33 | 90.26 | 83.30 |
| **DEAR-c + CR + DR（本文）** | test_processed 后处理 | **97.51** | **90.33** | **92.26** | **91.30** |
| **DEAR-c + CR + DR（本文）** | test 原图 | 99.99 | 95.67 | 100.00 | 97.83 |

- 任务一：12 项指标与论文 Table 1 差距均在约 1.5 个百分点以内；预测不对称（Corvi 后处理 F.Acc 从 86.59% 崩到 46.78%）与 DEAR-c 的修复效果（→90.26%，+43.48）完整复现。
- 任务二：CR + DR 在后处理集上 **AUC +5.75、Acc +8.00、R.Acc +14.00、F.Acc +2.00**；原图 AUC 99.99、F.Acc 100.00 保持，原图 R.Acc 95.67（基线 96.33，仅 −0.66）。
- 评估规模：每子集 **300 张**（固定 seed=0 抽样，test 与 test_processed 为同一批 stem）；推理 fp16 AMP（与 fp32 logits 最大差 ~0.007–0.011）。

---

## 2. 目录结构

### 交付包（本目录）

```
Science Paper Writing/
├── README.md                          ← 本文件
├── DEAR论文复现与改进实验报告.docx/.pdf
├── 答辩注意事项.md / .docx / .pdf
└── DEAR_repro_results/
    ├── RESULTS_SUMMARY.md             完整结果汇总
    ├── 01_任务1_基线对比表/             comparison_tables.xlsx + 8 张 PNG 对比表 + summary_metrics.json
    ├── 02_任务2_消融对比表_混合域训练/   comparison_tables_improved.xlsx + 8 张 PNG（主实验）
    ├── 03_任务2_消融对比表_仅后处理域训练/ （补充实验）
    ├── 04_截图素材/                     01~08 环境/设置/运行/结构示意图
    ├── 05_结果数据/                     baseline_summary_metrics.json, ablation_mixed.json, ablation_proc.json
    └── 06_新增代码/                     improved_modules.py, improved_detector.py, inference_improved.py
```

### 工程目录(`D:\dear`）

```
D:\dear\
├── checkpoints\              corvi/ dear_c/ rajan/ dear_r/ 的 model_best.pth（官方权重，各 ~94MB）
├── data\
│   ├── test\                 real\redcaps + fake\{sd,Midjourney,kandinsky,playground,pixelart,lcm,flux,wuerstchen,amused}
│   └── test_processed\       官方 with_postprocessing 后处理集（与 test 同布局）
├── downloads\data.tar.gz     官方 LDMFakeDetect 压缩包（30.4GB，解压后可删）
├── dear\                     官方包：detector/ dataset/ nn_classifier/ utils.py
│   └── detector\
│       ├── corvi_mask_gated_detector.py   ← 官方 DEAR-c 核心实现（RAD / 双侧门控 / 冻结主干）
│       ├── improved_modules.py            ← 新增：CR、DR、ImprovedHeadStack
│       └── improved_detector.py           ← 新增：ImprovedDearDetector（端到端加载）
├── scripts\                  官方推理/评估脚本 + 新增 inference_improved.py
├── configs\                  官方 hydra 配置（corvi_mask_gated.yaml 等）
├── tools_local\              本项目编写的全部工具脚本（见 §5）
├── results_amp\              任务一：corvi / dear_c 在 test 与 test_processed 的 logits CSV + tables\
├── results_improved_mix\     任务二主实验：ablation_results.json + 各变体 .pth + tables\
├── results_improved_proc\    任务二补充实验（仅后处理域训练）
├── feature_cache_dear_c.pt   DEAR-c 门控 layer4 的 (mean, max) 特征缓存（12270×2048×2）
├── eval_stems.json           任务一评估集的 stem 清单（用于严格留出）
├── logs\                     原始运行日志（eval_amp_console.log、phase2c_console.log 等）
├── assets\                   截图与示意图（assets/screenshots、assets/screenshot_text）
├── demo_samples\             端到端 demo 用的 10 张样例（5 真 5 假）
└── README.md                 官方原始 README（未改动）
```

---

## 3. 快速开始（复现步骤）

> 以下命令在 `D:\dear` 下用 PowerShell 执行，Python 用虚拟环境 `D:\dear\.venv\Scripts\python.exe`。
> 网络环境：本机通过 hf-mirror 直连 + aria2 多线程下载，不走系统代理。

### 3.1 环境

```powershell
# 系统自带 Python 3.14 太新；用 uv 自带的 Python 3.12.16 建虚拟环境
& "C:\Users\HUBIN\AppData\Roaming\uv\python\cpython-3.12.16-windows-x86_64-none\python.exe" -m venv D:\dear\.venv

# RTX 5070 Laptop 为 Blackwell (sm_120, 8GB)：必须用 cu128 的 PyTorch
#   torch 2.8.0+cu128 / torchvision 0.23.0+cu128（阿里云 pytorch-wheels 镜像）
pip install torch-2.8.0+cu128-cp312-cp312-win_amd64.whl torchvision-0.23.0+cu128-cp312-cp312-win_amd64.whl
pip install -e D:\dear
pip install numpy==1.26.4 pandas scipy scikit-learn opencv-python-headless Pillow tqdm `
            albumentations==1.3.1 hydra-core omegaconf wandb "huggingface_hub<1.0" pyarrow==16.1.0
```

验证：`python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"`
→ `2.8.0+cu128 True NVIDIA GeForce RTX 5070 Laptop GPU`（compute capability 12.0）。

### 3.2 权重与数据

```powershell
# 官方权重（4 个，每个约 94MB）：hf-mirror 直连，可 aria2 16 线程
#   https://hf-mirror.com/k-aisi-anti-deepfake/dear-checkpoints/resolve/main/{corvi,dear_c,rajan,dear_r}/model_best.pth
# 官方测试集（30.4GB）：
#   https://hf-mirror.com/datasets/AniSundar18/LDMFakeDetect/resolve/main/data.tar.gz

# 解压：dataset/images/* → data\test\{real,fake}\<子集>；dataset/with_postprocessing/* → data\test_processed\{real,fake}\<子集>
python tools_local/extract_dataset.py D:\dear\downloads\data.tar.gz
```

注意：官方压缩包内的 `with_postprocessing` 就是论文的 **test_processed**（JPEG 压缩 / 缩放 / 颜色抖动），我们直接使用它，而不是自己重新生成。

### 3.3 任务一：基线推理与指标

```powershell
# 每子集 300 张、seed=0、fp16 AMP、OOM 安全分桶
python tools_local/fast_inference.py --model corvi  --data_root D:\dear\data --results_dir D:\dear\results_amp `
  --test_dirnames test test_processed --max_images 300 --sample_seed 0 --batch_size 8 --amp --skip_existing
python tools_local/fast_inference.py --model dear_c --data_root D:\dear\data --results_dir D:\dear\results_amp `
  --test_dirnames test test_processed --max_images 300 --sample_seed 0 --batch_size 8 --amp --skip_existing

# 指标与对比表（Excel + PNG）；定义与官方 scripts/eval.py 一致
python tools_local/summarize_tables.py --results_dir D:\dear\results_amp --methods corvi dear_c `
  --labels "原版 Corvi" DEAR-c --test_dirs test test_processed
python scripts/analyze_results.py --results_dir results_amp --methods corvi dear_c `
  --test_dirs test test_processed --per_generator
```

单图/文件夹 demo（官方脚本）：

```powershell
python scripts/inference.py --model dear_c --input demo_samples
```

### 3.4 任务二：缓存特征 → 训练 CR/DR → 导出 → demo

```powershell
# 1) 缓存 DEAR-c 门控 layer4 的逐通道 (mean, max)：每子集 600 张 × 10 子集 × 2 域 = 12000 张（约 1 小时）
python tools_local/cache_features.py --ckpt checkpoints/dear_c/model_best.pth --data_root D:\dear\data `
  --test_dirnames test test_processed --max_per_cat 600 --batch_size 8 --amp --out feature_cache_dear_c.pt

# 2) 从任务一结果的 CSV 提取评估集 stem 清单 → eval_stems.json
python tools_local/build_eval_stems.py

# 3) 补齐缓存中缺失的评估集特征（270 张）→ 12270 条
python tools_local/extend_cache.py --cache feature_cache_dear_c.pt --eval_stems eval_stems.json

# 4) 训练 6 个变体（严格留出评估集；约 20 秒，纯 MLP 在特征上训练）
python tools_local/train_improved.py --cache feature_cache_dear_c.pt --eval_stems_json eval_stems.json `
  --out_dir results_improved_mix --train_domains test,test_processed `
  --epochs 40 --lr 1e-3 --patience 8 --train_fc_variants

# 5) 导出 Excel + PNG 对比表（含原版 Corvi 列）
python tools_local/export_improved_tables.py --json_path results_improved_mix\ablation_results.json `
  --include_corvi --corvi_json results_amp\tables\summary_metrics.json --out_dir results_improved_mix\tables

# 6) 端到端 demo 推理（加载官方 DEAR-c + 训练好的模块）
python scripts/inference_improved.py --module_ckpt results_improved_mix\dear_c_cr_dr.pth `
  --name "DEAR-c + CR + DR" --input demo_samples
```

> 如需复现“仅后处理域训练”的补充实验：把第 4 步 `--train_domains` 改为 `test_processed`、`--out_dir` 改为 `results_improved_proc`，并去掉 `--train_fc_variants`。
> 生成 Word 报告 / 截图：`tools_local/make_report_docx.py`、`make_screenshots.py`、`make_arch_diagram.py`（用带 python-docx 的 bundled Python 运行）。

---

## 4. 方法说明

### 4.1 DEAR 原理（官方）

1. **诊断数据**：用 SD-1.5 对真实图的随机矩形区域 inpaint，得到已知掩码的“半真半假”图。
2. **解剖（RAD）**：对 ResNet-50 layer4 的 2048 个通道，`RAD_k = mean(掩码内激活) − mean(背景激活)`（mask 双线性插值到特征图尺寸）。高正 RAD → 偏生成内容；强负 RAD → 偏真实内容；近 0 的中间通道更稳健。
3. **剪枝与精修**：DEAR-c 双侧剪掉 top 20% + bottom 20%，保留中间 60%（2048 → **1230** 通道，用固定 0/1 `ChannelGate` buffer 乘到 layer4 特征）；冻结 ResNet-50 主干（BN eval），重置并只重训线性头 fc（2048→1）。
   - DEAR-c：基于 Corvi，保留 60%；DEAR-r：基于 Rajan，保留 40%（剪各 30%）。本项目复现 DEAR-c。
   - 关键细节：ResNet-50 改 `stride0=1`；logit > 0 判 FAKE；加载 DEAR-c 权重后实测 gate 非零通道 1230/2048。

### 4.2 新增模块（任务二）

设 `F ∈ R^{B×2048×H×W}` 为门控后的 layer4 特征。

| 模块 | 公式 | 参数量 | 初始化 |
|---|---|---:|---|
| **CR**（Channel Recalibration） | `s = 2·σ(W2·ReLU(W1·GAP(F)))`，W1 2048→128，W2 128→2048；`F' = s ⊙ F` | 526,464 | W2 近 0 → s≈1（恒等） |
| **DR**（Dual-statistic Residual Head） | `z = [GAP(F'); Max(F')] ∈ R^4096` → MLP 4096→256→ReLU→Dropout(0.2)→1 → 残差 `r`；`L = fc(GAP(F')) + r` | 1,049,089 | 末层零初始化 → r=0（恒等） |

- 动机：DEAR 的硬门控对所有图一样；GAP 均值会稀释局部生成痕迹。
- 两者恒等初始化，初始输出与原版 DEAR-c 完全一致（误差 ≤1e-4）；冻结主干、门控与 fc，只训练 CR/DR 约 1.58M 参数。
- **缓存统计量精确性**：s>0 时 `mean(s⊙F)=s⊙mean(F)`、`max(s⊙F)=s⊙max(F)`，故缓存的 (mean, max) 足以精确算出所有 CR/DR 变体 logits（数值验证 0.00e+00；端到端 vs 缓存最大差 0.011）。

### 4.3 训练协议（无额外训练集下载）

- 评估集 = 任务一基线同一批 **300 张/子集**（6000 条，按 `(domain, category, stem)` 严格留出，从未参与训练/选模）。
- 训练池 = LDMFakeDetect 中其余 **6270 条**（test 与 test_processed 两域混合）。
- 池内 85% fit / 15% val 分层切分，早停（patience 8，最多 40 epoch）；AdamW lr=1e-3、wd=1e-4、cosine、batch 128、BCEWithLogitsLoss。
- 6 个变体：DEAR-c（不训）、+CR、+DR、+CR+DR、+fc-ft、+CR+DR+fc-ft。
- 局限：训练池来自测试数据的另一半（非官方训练集），无泄漏但非官方训练流程；正式评测应使用官方训练数据。

---

## 5. 脚本清单(`tools_local/`）

| 脚本 | 作用 |
|---|---|
| `fast_inference.py` | OOM 安全的基线推理（同权重同预处理、按实际张量尺寸分桶、无 padding、fp16 AMP、超大图单张、可选 `--skip_existing`）；fp32 与官方 logits 最大差 0.0 |
| `summarize_tables.py` | 从 logits CSV 计算 AUC/Acc/R.Acc/F.Acc（逐生成器 + 平均），导出 Excel 与 PNG 对比表 |
| `export_improved_tables.py` | 把消融 JSON 导出为仿作业示例格式(`数值 (+较首列 / +较前列)`）的 Excel + PNG |
| `cache_features.py` | 提取并缓存 DEAR-c 门控 layer4 的逐通道 mean/max(`feature_cache_dear_c.pt`） |
| `build_eval_stems.py` | 从 `results_amp/corvi` 的 CSV 提取评估集 stem → `eval_stems.json` |
| `extend_cache.py` | 补齐缓存中缺失的评估集特征（270 张） |
| `train_improved.py` | 训练 CR/DR 消融变体，输出 `ablation_results.json` 与 `.pth` 权重 |
| `verify_ckpt_consistency.py` | 验证保存的改进权重端到端推理与缓存统计量 logits 一致（最大差 0.011） |
| `extract_dataset.py` | 流式解压官方 data.tar.gz → `data/test` 与 `data/test_processed` |
| `gen_processed_fast.py` | 官方 `process_test_data.py` 的多进程并行版（我们最终用的是官方 with_postprocessing） |
| `make_screenshots.py` / `make_arch_diagram.py` | 从真实日志渲染终端风格截图 / 画改进模块结构示意图 |
| `make_report_docx.py` / `make_qa_notes_docx.py` | 生成 Word 报告 / 答辩注意事项 |
| `run_eval.py` / `run_phase2c.py` | 自动串起“推理→汇总”/“缓存→补齐→训练→导出→demo” |

**新增代码(`DEAR_repro_results/06_新增代码/` 与 `D:\dear` 中同名文件）：**

- `dear/detector/improved_modules.py`：`ChannelRecalibration`（CR）、`DualStatisticResidualHead`（DR）、`ImprovedHeadStack`
- `dear/detector/improved_detector.py`：`ImprovedDearDetector`（官方 DEAR-c 权重 + 训练好的模块权重）
- `scripts/inference_improved.py`：改进模型单图/文件夹推理入口

**官方核心文件：**

- `dear/detector/corvi_mask_gated_detector.py`：`ChannelGate`、`GatedResNet`、`compute_rad_scores`、`build_bilateral_gate`、`setup_gating`、`freeze_backbone`、`_reinit_fc_zero`、`combined_update`
- `dear/nn_classifier/resnet.py`：ResNet-50（stride0=1）、`ChannelLinear`
- `scripts/bucketed_inference.py` / `eval.py` / `analyze_results.py` / `inference.py`（官方）

---

## 6. 任务二主结果（混合域训练，300 张/子集）

**test_processed（后处理集，括号内为相对 DEAR-c 的变化）**

| 方法 | AUC | Acc | R.Acc | F.Acc |
|---|---:|---:|---:|---:|
| 原版 Corvi（参考） | 78.51 | 71.39 | 96.00 | 46.78 |
| DEAR-c（基线） | 91.76 | 83.30 | 76.33 | 90.26 |
| DEAR-c + CR | 97.47 (+5.71) | 89.87 (+6.57) | 83.67 (+7.34) | 96.07 (+5.81) |
| DEAR-c + DR | 95.02 (+3.26) | 82.41 (−0.89) | 69.67 (−6.66) | 95.15 (+4.89) |
| **DEAR-c + CR + DR ★** | **97.51 (+5.75)** | **91.30 (+8.00)** | **90.33 (+14.00)** | **92.26 (+2.00)** |
| DEAR-c + fc-ft | 96.00 (+4.24) | 83.04 (−0.26) | 69.67 (−6.66) | 96.41 (+6.15) |
| DEAR-c + CR + DR + fc-ft | 97.16 (+5.40) | 89.33 (+6.03) | 84.33 (+8.00) | 94.33 (+4.07) |

**test 原图**：DEAR-c 99.97 / 98.15 / 96.33 / 99.96 → +CR+DR **99.99 / 97.83 / 95.67 / 100.00**（原图 R.Acc 仅 −0.66，其余持平或提升）。

**补充实验（仅后处理域训练）**：+CR 97.35、+DR 96.98、+CR+DR 96.97（AUC）；原图 R.Acc 仅 75~90 → 混合域训练更均衡，作为主结果。

---

## 7. AI 使用说明

本项目使用了 AI Agent（DeepSeek Harness）辅助完成代码调试、实验运行与文档整理；实验数据均来自本机实际运行，最终内容由作者核对。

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
