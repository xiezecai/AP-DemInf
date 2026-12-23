# 实验结果与报告取数指南

[全部 41 份仿真记录](rollouts.csv)合计 7,750 回合，包含旧模型补评测与不同实验协议，不应合并计算整体成功率。每行的 relative_file 都相对于本目录。原始成功判定为一回合内至少一次达到环境成功条件，最多 400 步。

## 报告主表

| 内容 | 文件 | 适用范围 |
|---|---|---|
| 实验协议及 seed 1 来源 | [manifest.json](ap_suite_v1/manifest.json) | 其中 checkpoint 路径记录历史来源，权重保留在本地 |
| 每个训练种子 | [per_seed.csv](ap_suite_v1/per_seed.csv) | 2 个任务 × 2 种历史长度 × 2 种方法 × 3 个种子 |
| 均值和样本标准差 | [mean_sd.csv](ap_suite_v1/mean_sd.csv) · [PDF](ap_suite_v1/cross_task.pdf) | 率以 0–1 保存，报告中乘 100 |
| 配对差值 | [paired_seed_effects.csv](ap_suite_v1/paired_seed_effects.csv) | 辅助组减基线，3 个配对训练种子，近似 t 区间，自由度 2 |
| 冻结表示诊断 | [probe_summary.csv](ap_suite_v1/probe_summary.csv) · [PDF](ap_suite_v1/frozen_probes.pdf) | 编码器固定为 seed 1，3 个预测头种子，每条验证轨迹等权 |
| λ 消融 | [lambda_sweep.csv](ap_suite_v1/lambda_sweep.csv) · [PDF](ap_suite_v1/lambda_sensitivity.pdf) | Can H1，单训练种子，λ=1 复用主实验 |
| Square 子集与验证误差 | [square_diagnostic.json](ap_suite_v1/square_diagnostic.json) | 标签、替换 ID、位姿、长度、动作分布和时间三等分误差 |

**主实验数据定位。** seed 1 使用 [Can 时序对照](can_temporal_seed1/)、[Can 四帧改进](can_predictive_seed1/aux12/) 和 [跨任务补充](predictive_cross_seed1/)。seed 2、3 使用 [ap_suite_v1](ap_suite_v1/) 下的 `{seed}_{task}_{H}_{base或aux}`。每组可查 `eval_results.json`、`selection.json`、`scores/*_mh.csv`、`policy/config.json` 及 `policy/val.csv`。各组评测按 10000 加回合序号设置 NumPy 随机种子，未保存可逐帧重放的初始状态库。

**结果边界。** H4 的冻结预测误差在两任务均下降，H1 均上升。Can 单帧 75% 是 seed 1 的结果。λ=0 保留了辅助头，实测 52.5%，与无辅助头的 63% 不等价。Square 轨迹按时间三等分，不能据此认定具体操作阶段的失败原因。

## 早期复现、消融与探索

| 实验 | 证据与说明 |
|---|---|
| State DemInf | [Can 汇总与数据校验值](can_baseline/summary.json) · [Square 评分](square_state_seed1/scores/square_mh.csv) |
| Can Image | [小规模评分](can_image_local_1000/scores/can_mh.csv) · [显存试跑](can_image_paper_probe/) · [完整评分](can_image_paper_seed1/summary.json)，无图像策略成功率 |
| Can 最初 50 回合 | [全量](can_state_bc_full_seed1/) · [半量两组](can_state_bc_half_seed1/)，仅作试跑对照 |
| Can 后续 200 回合 | [评测目录](can_state_bc_eval200_seed1/)，全量 56%、随机 57%、DemInf 68.5%，普通 reset |
| Square 早期 200 回合 | [原始目录](square_state_seed1/)，全量 13.5%、随机 7%、DemInf 20% |
| 停顿与初始位姿 | [阈值扫描](pause_diagnostic_seed1/diagnostic_summary.json) · [片段与位姿](pause_diagnostic_seed1/followup/summary.json) · [抽查图](pause_diagnostic_seed1/followup/) |
| 覆盖筛选 | [Can](coverage_selection_seed1/can/summary.json) · [Square](coverage_selection_seed1/square/summary.json)，仅离线诊断 |
| 时序窗口 H1K1、H4K1、H1K4、H4K4 | [配置](can_temporal_seed1/manifest.json) · [评测与筛选](can_temporal_seed1/)，下游 BC 始终使用单帧、单步 |
| 原始状态预测 | [seed 1](can_history_prediction_seed1/) · [seed 2](can_history_prediction_seed2/) · [seed 3](can_history_prediction_seed3/) |
| 冻结潜变量预测 | [seed 1](can_latent_history_prediction_seed1/) · [seed 2](can_latent_history_prediction_seed2/) · [seed 3](can_latent_history_prediction_seed3/) |
| 12/24 维与辅助监督 | [容量消融](can_predictive_seed1/summary.json) · [冻结探针](can_predictive_seed1/probe/comparison.json) |
| 单种子跨任务 | [汇总](predictive_cross_seed1/summary.json) · [实验协议](predictive_cross_seed1/manifest.json) |

早期基线与后续受控实验的训练、评分和初始化设置存在差异。报告以三种子对照为主，早期 68.5% 不作为四帧改进的直接对照。

## 归档约定

原始分数和筛选标记从本地 pickle 导出为 CSV。episode 为原数据的 demo 编号，selected 为 0/1。NPZ 保存派生特征、归一化参数或逐帧分数，探针文件已去除逐帧动作目标。逐轨迹预测误差见各探针目录的 results.json。历史配置中的路径已相对化，部分指向未随库发布的 checkpoint 或运行时 pickle。未收录原始 HDF5、RLDS、完整训练日志、模型权重或 TensorBoard 事件。文件校验清单见 [SHA256SUMS](SHA256SUMS)。
