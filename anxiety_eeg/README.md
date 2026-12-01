# anxiety-eeg: 基于跨被试脑电表征对齐的大学生亚临床焦虑量化

本项目是大学生创新创业训练计划（大创）结题工作的可复现实验代码，研究问题是：

> 仅使用静息态脑电（EEG），能否在**未见被试**上判断大学生的亚临床焦虑等级（STAI-S 低/中/高，**三分类**），
> 以及自监督预训练与跨被试表征对齐能带来多少增益？

> **任务变更**：本项目最初按立项书做 STAI-S 连续回归，但发现回归单次估计方差极大（两个折划分种子上 ρ 分别为 0.384 与 0.165）。
> 因此**主任务改为 STAI-S 三分类（低/中/高）**，回归与二分类保留为历史/参照结果。

## 数据

- **OpenNeuro ds007609 — Resting-State EEG and Trait Anxiety**
  （Shalamberidze, Nash & Caplan, 2025, *Imaging Neuroscience*）。
  数据许可存在不一致：README 标注 CC BY 4.0，`dataset_description.json` 标注 CC0；
  再分发前应与作者确认。
- 51 名大学生，256 通道 EGI，500 Hz，4 分钟静息态（睁眼/闭眼各 2 个 1 分钟区块），
  配套 STAI 状态/特质焦虑量表、TIPI、BIS 量表。
- 数据不进入版本控制，由 `scripts/download_data.py` 下载（约 7.5 GB，仅预处理数据）。
- **事件时间轴**：5/51 名被试的 `events.tsv` 与预处理文件内提示音存在 5.95–31.31 秒偏移。
  `scripts/apply_event_correction.py` 可生成校正副本；主结果保留原始事件表，敏感性分析见报告 6.3。

## 目录

```
scripts/            下载、预处理、训练入口
src/anxiety_eeg/    数据读取、特征、模型、训练与评价
configs/            实验配置
results/            指标、预测、日志（git 忽略大文件）
report/             结题报告与图表
```

## 复现步骤

```powershell
# 1. 环境（Python 3.11）
python -m venv --system-site-packages .venv
.\.venv\Scripts\pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 2. 下载数据
.\.venv\Scripts\python scripts\download_data.py

# 3. 预处理为按被试的 npz
.\.venv\Scripts\python scripts\prepare_data.py
.\.venv\Scripts\python scripts\make_phenotypes.py

# 4. 自监督预训练（按外层折，仅训练被试）
.\.venv\Scripts\python scripts\run_ssl.py --name ssl_align
.\.venv\Scripts\python scripts\run_ssl.py --name ssl_noalign --overrides '{"w_coral":0}'

# 5. 主任务：STAI-S 三分类（非周期特征 → PCA → 有序逻辑回归，5 个折划分种子）+ 图
.\.venv\Scripts\python scripts\run_multiclass.py
.\.venv\Scripts\python scripts\make_multiclass_assets.py

# 6. 历史参照：连续回归与二分类、基线（状态焦虑，睁眼条件）
.\.venv\Scripts\python scripts\run_downstream.py --ssl-name ssl_noalign --task regression --target state --block eo --out state_noalign_eo
.\.venv\Scripts\python scripts\cache_ssl_features.py --runs ssl_align,ssl_noalign,ssl_mae,ssl_cl --seeds 0 --blocks eo,ec,all
.\.venv\Scripts\python scripts\run_improved.py

# 7. 汇总、统计与作图
.\.venv\Scripts\python scripts\stats_tables.py
.\.venv\Scripts\python scripts\make_report_assets.py
.\.venv\Scripts\python scripts\make_improved_assets.py

# 8. 生成排版后的 HTML / DOCX
.\.venv\Scripts\python scripts\build_report.py

# 9. 验收：报告数字一致性 + 泄漏/统计回归测试
.\.venv\Scripts\python scripts\verify_report_numbers.py
.\.venv\Scripts\python -m pytest tests -q
```

## 主要结果（STAI-S 三分类，睁眼，5 个折划分种子，N=51）

**主任务：低/中/高三分类**（非周期特征 192 维 → PCA → 有序逻辑回归；每折用训练被试 33/67 百分位切档）

| 指标 | 均值 ± SD（5 个折划分种子） | 随机水平 |
|---|---:|---:|
| macro-AUC | **0.605 ± 0.048** | 0.5 |
| 平衡准确率 | **0.401 ± 0.060** | 0.333 |
| 准确率 | 0.408 ± 0.055 | 0.333 |
| Cohen's κ | **0.104 ± 0.091** | 0 |
| 有序 MAE | 0.741 ± 0.068 | — |

5 个种子中 **3 个置换检验显著**（p = 0.014、0.014、0.027），2 个不显著（p = 0.29、0.45）。混淆矩阵显示：**高焦虑档可较可靠识别，中间档几乎不可分**——三分类明显难于二分类。

**参照任务（二分类，中位数切分）**：同一非周期特征 + PCA + L2 逻辑回归，5 个种子 **AUC = 0.727 ± 0.018、平衡准确率 = 0.657 ± 0.028**（各种子 p ≤ 0.019）。二分类只区分两端，故明显优于三分类；二者读同一份弱信号（AUC 0.73 ↔ r ≈ 0.40）。

**历史参照（连续回归，非主任务）**：SSL 编码器（MAE+CL）+ Ridge，seed 0 ρ = 0.384（p = 0.0064，MAE 8.03，MSE 97.7），seed 1 ρ = 0.165。按协作文档口径复现的 4 维 Fz/Pz θ+α 功率岭回归基线最好 MSE 109.6（ρ = 0.211），故不声称 SSL 优于手工功率特征。

STAI-T 与 BIS 不可预测（|ρ| ≤ 0.13，p > 0.4）。详见 [`report/结题报告.md`](report/结题报告.md)。

## 科学边界

- STAI 是自评量表，不是临床诊断；本项目输出的是**与焦虑自评相关的神经表征**，
  不能用于个体诊断或替代专业评估。
- 所有评价按被试分组（cross-subject），不共享同一被试的窗口。
- 自监督预训练只使用每个外层折训练被试的无标签 EEG；不使用测试被试的任何数据。
- 报告同时给出窗口级与被试级指标；被试级为主要口径。
