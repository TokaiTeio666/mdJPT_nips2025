# anxiety-eeg: 基于跨被试脑电表征对齐的大学生亚临床焦虑量化

本项目是大学生创新创业训练计划（大创）结题工作的可复现实验代码，研究问题是：

> 仅使用静息态脑电（EEG），能否在**未见被试**上量化大学生的亚临床焦虑水平（STAI 量表分数），
> 以及自监督预训练与跨被试表征对齐能带来多少增益？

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

# 5. 下游回归/分类与基线（主分析：状态焦虑，睁眼条件）
.\.venv\Scripts\python scripts\run_downstream.py --ssl-name ssl_noalign --task regression --target state --block eo --out state_noalign_eo

# 6. 改进套件：缓存 SSL 特征、嵌套调参、非周期特征分类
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

## 主要结果（STAI-S，睁眼，5 折按被试分组交叉验证，N=51）

| 方法 | 被试级 Spearman ρ | 95% CI | 置换 p | MAE | MSE |
|---|---:|---|---:|---:|---:|
| **SSL 编码器（MAE+CL）+ Ridge（最终模型）** | **0.384** | [0.12, 0.60] | **0.0064** | **8.03** | **97.7** |
| SSL 编码器（MAE+CL+CORAL）+ Ridge | 0.364 | [0.11, 0.57] | 0.010 | 8.09 | 98.4 |
| 随机编码器 + Ridge | −0.05 | [−0.33, 0.24] | 0.71 | 12.08 | 321.3 |
| 频带功率 + Ridge | 0.05 | [−0.23, 0.31] | 0.75 | 10.30 | 167.5 |
| 人口学 | −0.06 | [−0.34, 0.23] | 0.66 | 8.36 | 110.3 |

**高/低状态焦虑分类**：非周期（1/f）斜率 + 去背景残差频带功率（192 维）→ PCA → L2 逻辑回归，5 个折划分种子 **AUC = 0.727 ± 0.018、平衡准确率 = 0.657 ± 0.028**（各种子置换 p ≤ 0.019）。事件时间轴校正后为 AUC = 0.721 ± 0.014、平衡准确率 = 0.664 ± 0.017，结论稳定。

**与简单基线的对照（重要）**：按 STAI 协作文档口径复现的 4 维 Fz/Pz θ+α 功率岭回归基线最好可达 **MSE 109.6 / ρ = 0.211**。SSL 在 seed 0（97.7）优于该基线，但 seed 1（117.4）劣于它，因此本项目不声称 SSL 优于手工功率特征。

STAI-T 与 BIS 不可预测（|ρ| ≤ 0.13，p > 0.4）。详见 [`report/结题报告.md`](report/结题报告.md)。

## 科学边界

- STAI 是自评量表，不是临床诊断；本项目输出的是**与焦虑自评相关的神经表征**，
  不能用于个体诊断或替代专业评估。
- 所有评价按被试分组（cross-subject），不共享同一被试的窗口。
- 自监督预训练只使用每个外层折训练被试的无标签 EEG；不使用测试被试的任何数据。
- 报告同时给出窗口级与被试级指标；被试级为主要口径。
