# AP-DemInf · 机器人示范数据筛选的复现与改进

通信信号分析期末论文 · Term Paper for Communication Signal Analysis

基于 [DemInf 原论文（RSS 2025）](https://www.roboticsproceedings.org/rss21/p023.pdf) 和 [作者代码](https://github.com/jhejna/demonstration-information) 的课程实验。我们在 RoboMimic Can、Square 两个任务上，研究状态 VAE 加入动作预测监督后，筛选出的示范能否训练出更好的策略。

[论文 PDF](paper/AP-DemInf-Zecai-Xie.pdf) · [LaTeX 与图表复核](paper/README.md) · [实验结果索引](results/README.md) · [复现指南](docs/REPRODUCE.md) · [主实验与早期评测记录](results/rollouts.csv) · [改进模型](openx/algs/action_predictive_vae.py) · [上游说明](docs/UPSTREAM.md)

## 论文与实验

[AP-DemInf: Action-Predictive State Embeddings for Robot Demonstration Curation](paper/AP-DemInf-Zecai-Xie.pdf) · Zecai Xie

![动作预测辅助训练与轨迹筛选](paper/architecture.png)

论文主实验与补充实验共覆盖 75 个策略、15,000 个评测回合。[主实验](results/ap_suite_v1/per_seed.csv)包含 24 个策略，[补充逐回合记录](paper/evidence/extra_trials.csv)包含另外 51 个策略。早期试验与这两组有重叠。

- [历史长度](paper/evidence/history.csv)与[保留比例](paper/evidence/budget.csv)消融在 Can 上比较窗口和数据预算。
- [辅助损失权重扫描](paper/evidence/per_seed.csv)覆盖两个任务、七个权重和三个种子。其中 16 个策略复用已有实验。提高权重后两任务的评分相关性均有改善，但策略收益方向不同。主结果保留 λ=1。

## 方法

在原有状态重建损失和 KL 散度之外，添加一个 128 维隐藏层的 MLP，用状态后验均值预测当前的七维动作。训练目标为

$$
L = L_{recon} + 0.05 D_{KL} + \lambda L_{action}.
$$

主实验取 λ=1。辅助头只在训练时使用。评分阶段沿用 KSG，保留得分最高的 135/270 条训练轨迹。H1 表示当前帧，H4 表示含当前帧的四帧因果历史。两组均预测单步动作。下游策略统一为单帧 State BC，论文的图像 BC 不在本次策略实验范围内。

## 主要结果

每个设置独立训练 3 个种子，每个种子评测 200 回合。表中为成功率均值 ± 样本标准差，变化以百分点计。

| 任务 | 历史 | 同窗口无辅助头 | 加入动作监督 | 变化 |
|---|---|---:|---:|---:|
| Can | H1 | 65.67 ± 4.19% | 67.33 ± 6.66% | +1.67 |
| Can | H4 | 62.00 ± 8.23% | **69.17 ± 5.51%** | **+7.17** |
| Square | H1 | 21.50 ± 1.32% | 19.83 ± 5.35% | −1.67 |
| Square | H4 | 21.83 ± 2.75% | 22.17 ± 1.89% | +0.33 |

![三种子成功率和评分相关性](results/ap_suite_v1/cross_task.png)

12 次同任务、同历史长度、同种子的比较中，轨迹评分与人工质量标签的相关性均有提高。Can H4 的成功率在三个种子上都提高了，Square 的策略收益有限。评分相关性不能代替仿真评测。只有三个训练种子，区间估计应谨慎解释。

## 快速核验

在仓库根目录执行。下列命令不需要 GPU、原始数据或模型权重。

```bash
python scripts/verify_results.py
python -m pip install numpy scipy matplotlib
MPLBACKEND=Agg python scripts/ap_analysis.py archive
```

重算的表格和图表写入 `recomputed/`，归档结果保留在 `results/`。训练环境和数据准备见[复现指南](docs/REPRODUCE.md)。

## 来源与许可

本项目基于 Joey Hejna 等人的 *Robot Data Curation with Mutual Information Estimators*，上游代码版本为 `232151defb258b5ceb0a6b62644574b57d981b58`。[MIT 许可证](LICENSE)及原作者版权声明已保留。AP-DemInf 是本课程实验使用的简称。数据、模拟器及第三方依赖遵循各自的使用条款。
