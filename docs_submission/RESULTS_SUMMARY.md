# DEAR 复现 + 改进模块 实验结果汇总

项目位置：`D:\dear`（源码官方仓库 anti-fake/dear，2026-07-24 版本）
环境：Windows + Python 3.12.16 + PyTorch 2.8.0+cu128，GPU: NVIDIA GeForce RTX 5070 Laptop (8GB, sm_120)

---

## 一、任务 1：官方权重复现（Table 1）

- 权重：官方 `checkpoints/corvi/model_best.pth`、`checkpoints/dear_c/model_best.pth`（另下了 rajan / dear_r 备用）
- 测试集：官方 `LDMFakeDetect`（`data/test`: redcaps 真图 3000 张 + 9 类生成器假图各 3000~3150 张）
- 后处理测试集：官方数据包自带的 `with_postprocessing`（即论文 Table 1 的 test_processed，已从 `data_aux` 移入 `data/test_processed`）
- 评估协议：每个子集按 stem 固定随机种子（seed=0）抽 **300 张**；预处理 ToTensor + ImageNet 归一化，不 resize；fp16 AMP 推理
- 指标定义与官方 `scripts/eval.py` 一致：logit > 0 判 FAKE；AUC 为 ROC-AUC；R.Acc/F.Acc 为真/假图准确率；Acc=(R.Acc+F.Acc)/2；对 9 个生成器取平均

### 1.1 本机复现结果 vs 论文 Table 1

| 方法 | 测试集 | AUC | R.Acc | F.Acc | Acc | 论文 (AUC / R.Acc / F.Acc) |
|---|---|---:|---:|---:|---:|---|
| 原版 Corvi | test 原图 | 98.40 | 99.33 | 86.59 | 92.96 | 98.5 / 99.9 / 86.5 |
| DEAR-c | test 原图 | 99.97 | 96.33 | 99.96 | 98.15 | 100.0 / 96.3 / 100.0 |
| 原版 Corvi | test_processed | 78.51 | 96.00 | 46.78 | 71.39 | 79.2 / 97.3 / 47.7 |
| DEAR-c | test_processed | 91.76 | 76.33 | 90.26 | 83.30 | 92.3 / 76.5 / 90.2 |

结论：四项主要指标与论文差距均在 ~1.5 个点以内，**核心现象完整复现**（原版 Corvi 后处理后 F.Acc 由 86.6% 崩到 46.8%，DEAR-c 提升到 90.3%，+43.5 个点）。

详细逐生成器结果见 `results_amp/tables/summary_metrics.json`、`results_amp/tables/*.png`、`results_amp/tables/comparison_tables.xlsx`。

### 1.2 环境/数据坑与处理
- 官方 `bucketed_inference.py` 默认 batch 256 在 8GB 显存会 OOM；改用 `tools_local/fast_inference.py`（同预处理、同权重、按实际尺寸分组，不做 padding；fp32 下与官方逐张推理 logits 最大差 = 0.0）
- 超大图（redcaps 中 19 张 >1.4MP，最大 4464x3312）单独 fp16 推理；最终 300 张抽样全部成功（skipped=0）
- 官方 `process_test_data.py` 是单进程；我们在发现官方包内已带 `with_postprocessing` 后直接使用官方后处理集（另外也写了一个并行版生成脚本，产出保存在 `data/test_processed_ours`）

---

## 二、任务 2：在 DEAR-c 基础上增加模块提高鲁棒性

新增模块代码：`dear/detector/improved_modules.py`、`dear/detector/improved_detector.py`、`scripts/inference_improved.py`

### 2.1 模块设计（均不修改 ResNet-50 主干，保留 DEAR 的 0/1 RAD 硬门控 1230/2048 通道）
- **CR — Channel Recalibration（SE 风格通道软重标定）**：
  `s = 2 * sigmoid(W2 * ReLU(W1 * GAP(F)))`，`F' = F * s`；W1: 2048→128，W2: 128→2048；参数量 526,464。
  让 DEAR 保留的通道按图片内容自适应加权（原版 DEAR 门控是固定硬 0/1）。
- **DR — Dual-statistic Residual Head（均值+极值双统计残差分类头）**：
  `z = concat(mean(F'), max(F')) ∈ R^4096 → MLP(4096→256→ReLU→Dropout0.2→1)`，与 fc(GAP(F')) 相加作为最终 logit；参数量 1,049,089。
  引入通道空间最大值统计，补充 GAP 会稀释局部生成痕迹的不足。
- 两个模块都做了**恒等初始化**（s≈1、残差末层零初始化），初始时输出与原版 DEAR-c 完全一致（数值验证误差 ≤ 1e-4）。

### 2.2 训练协议（不下载额外数据集，严格留出）
- 用 DEAR-c 门控后 layer4 特征统计量（每图 mean、max，各 2048 维）缓存（12,270 张图，含 test 与 test_processed 两域）。
  由于 CR 的 s>0，mean/max 对通道缩放严格等变，缓存统计量可**精确**计算所有 CR/DR 变体 logits（数值验证误差 0.00e+00；端到端 vs 缓存 logits 最大差 0.011）。
- **评估集 = 任务 1 基线所用的同一批 300 张/子集**（共 6000 张，严格留出，从未参与训练）
- 训练池 = 同两域中其余 6,270 张（每个子集另 300 张）；内部 85% fit / 15% val 早停（patience 8，最多 40 epoch）
- 优化器 AdamW lr=1e-3, wd=1e-4, cosine，batch 128，BCEWithLogitsLoss；只训练新增模块参数（fc 冻结，另做了微调 fc 的对照变体）
- 特征为 fp16 缓存

### 2.3 消融结果（主实验：混合域训练，即训练池同时含原图与后处理图）

**test_processed（后处理鲁棒性，300 张/子集）**

| 方法 | AUC | Acc | R.Acc | F.Acc |
|---|---:|---:|---:|---:|
| 原版 Corvi | 78.51 | 71.39 | 96.00 | 46.78 |
| DEAR-c（基线） | 91.76 | 83.30 | 76.33 | 90.26 |
| DEAR-c + CR | 97.47 (+5.71) | 89.87 (+6.57) | 83.67 (+7.34) | 96.07 (+5.81) |
| DEAR-c + DR | 95.02 (+3.26) | 82.41 (-0.89) | 69.67 (-6.66) | 95.15 (+4.89) |
| **DEAR-c + CR + DR（推荐）** | **97.51 (+5.75)** | **91.30 (+8.00)** | **90.33 (+14.00)** | **92.26 (+2.00)** |
| DEAR-c + fc-ft（仅微调 fc 对照） | 96.00 (+4.24) | 83.04 (-0.26) | 69.67 (-6.66) | 96.41 (+6.15) |
| DEAR-c + CR + DR + fc-ft | 97.16 (+5.40) | 89.33 (+6.03) | 84.33 (+8.00) | 94.33 (+4.07) |

**test 原图（不牺牲原图性能）**

| 方法 | AUC | Acc | R.Acc | F.Acc |
|---|---:|---:|---:|---:|
| DEAR-c（基线） | 99.97 | 98.15 | 96.33 | 99.96 |
| DEAR-c + CR | 100.00 | 95.17 | 90.33 | 100.00 |
| DEAR-c + DR | 99.99 | 94.50 | 89.00 | 100.00 |
| **DEAR-c + CR + DR（推荐）** | **99.99** | **97.83** | **95.67** | **100.00** |
| DEAR-c + fc-ft | 100.00 | 93.00 | 86.00 | 100.00 |
| DEAR-c + CR + DR + fc-ft | 100.00 | 96.83 | 93.67 | 100.00 |

**推荐配置 DEAR-c + CR + DR**：后处理 AUC 91.76→97.51（+5.75）、Acc 83.30→91.30（+8.00）、R.Acc 76.33→90.33（+14.00）、F.Acc 90.26→92.26（+2.00）；原图 AUC 99.97→99.99、F.Acc 100.00 保持、R.Acc 96.33→95.67（-0.66，唯一轻微代价）。

### 2.4 次实验：只用后处理域（test_processed 域）训练池
| 方法 | AUC | Acc | R.Acc | F.Acc |
|---|---:|---:|---:|---:|
| DEAR-c | 91.76 | 83.30 | 76.33 | 90.26 |
| + CR | 97.35 | 86.02 | 74.00 | 98.04 |
| + DR | 96.98 | 87.13 | 77.00 | 97.26 |
| + CR + DR | 96.97 | 89.76 | 84.00 | 95.52 |

结论：只训后处理域虽然处理后 F.Acc 更高，但原图 R.Acc 大幅下降（~75-78%）；**混合域训练的 CR+DR 综合最均衡**。

---

## 三、产物清单

- **`DEAR论文复现与改进实验报告.docx`（23 页，含 15 张图、7 张表）**：工作目录及 `DEAR_repro_results/` 下均有；同名 PDF 便于预览。

- `results_amp/tables/`：任务 1 基线对比表（xlsx + 8 张 PNG 对比表 + summary_metrics.json）
- `results_improved_mix/tables/`：任务 2 主消融对比表（xlsx + 8 张 PNG）
- `results_improved_proc/tables/`：任务 2 次实验对比表（xlsx + 8 张 PNG）
- `results_improved_mix/`、`results_improved_proc/`：各变体 checkpoint（`dear_c_cr_dr.pth` 等）与 `ablation_results.json`
- `assets/screenshots/`：7 张截图素材
  - 01_环境与GPU检查、02_实验设置_模型与配置、03_运行截图_基线推理日志、04_运行截图_官方指标汇总、
  - 05_运行截图_改进模块训练与消融、06_运行截图_改进模型推理demo、07_实验设置_改进模块结构
- `logs/`：原始运行日志（eval_amp_console.log、phase2c_console.log 等）
- `feature_cache_dear_c.pt`：DEAR-c 特征统计缓存（12,270×2048 mean/max）

## 四、说明与局限
- 为在 8GB 显存 + 有限时间内完成，每类抽 300 张（论文为全量）；但四个方法/全部对比都在**完全相同**的 300 张/子集上评估，对比公平。
- 推理/特征缓存使用 fp16 AMP（fp32 对照 logits 误差 ~0.007，指标不受影响）。
- 任务 2 没有下载官方训练集/Inpaint 数据集，而是把 LDMFakeDetect 测试数据按子集另留 300 张作为改进模块的训练池（与评估集严格不相交）。这是本项目在“不下载额外数据集”约束下的权宜训练协议，正式论文中应换用官方训练集重新训练模块。

---

---

## AI 使用说明

本项目使用了 AI Agent（DeepSeek Harness）辅助完成代码调试、实验运行与文档整理；实验数据均来自本机实际运行，最终内容由作者核对。
