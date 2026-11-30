# 实验结果索引

所有指标均由 `scripts/run_downstream.py` 生成，`metrics.json` 为权威数值来源。
评价协议：5 折按被试分组交叉验证（`runs/folds/seed{0,1}.json`），被试级聚合，
被试级 bootstrap 95% CI，双侧标签置换检验。

## 主目标：STAI-S（状态焦虑），睁眼条件

| 目录 | 说明 |
|---|---|
| `state_full_eo/` | 完整方法集（含深度微调）+ 5 折线性探针模型（`probes/`）与微调权重（`models/`） |
| `state_controls_eo/` | 关键对照：随机初始化编码器、人口学、频带功率 |
| `state_baselines_eo/` | 其余频带功率基线（PLS、SVR、文献 6 电极特征） |
| `state_ssl_mae/` | 消融：仅掩码重建 |
| `state_ssl_cl/` | 消融：仅对比学习 |
| `state_ssl_noalign/` | 消融：MAE + 对比（无 CORAL） |
| `state_ssl_shuffle/` | 对照：窗口时序打乱的预训练 |
| `state_ec/` | 闭眼条件 |
| `state_all/` | 睁眼 + 闭眼合并 |
| `state_cls_eo/` | 中位数分类（初版，探索性） |
| `state_seed1/` | 第二个折划分种子（重新预训练） |
| `improved/` | **改进套件**：下游调参表、最终回归模型（MAE+CL）、非周期特征分类（5 个折划分种子） |

## 次目标：STAI-T 与 BIS，睁眼条件

| 目录 | 说明 |
|---|---|
| `ssl_align_regression_trait_eo_seed0/` | STAI-T 全方法集 |
| `ssl_align_regression_bis_eo_seed0/` | BIS 全方法集 |
| `ssl_align_regression_trait_ec_seed0/` | STAI-T 闭眼对照 |
| `ssl_align_classification_trait_eo_seed0/` | STAI-T 中位数分类 |
| `multiseed_baseline_seed1..4/` | 频带功率基线在 4 个额外折划分种子上的稳定性 |

## 汇总文件

- `summary_all.csv`：所有运行 × 变体的扁平表
- `tables/`：带 BH-FDR 校正的报告表格
- `literature_replication*.csv/json`：零阶关联比较（Welch / Hilbert / P-episode）
- `probes.json`：表示探针（睁眼/闭眼解码、被试身份识别）

## 权重

- `runs/ssl/<name>/seed<k>/fold<k>.pt`：预训练编码器（含配置与训练历史）
- `results/state_full_eo/probes/fold<k>.joblib`：STAI-S 线性探针（Ridge + 标准化器）
- `results/state_full_eo/models/fold<k>_ssl_finetune.pt`：端到端微调模型

推理见 `scripts/predict_state.py`。
