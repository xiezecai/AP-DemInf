# AP-DemInf 论文与实验复核

英文论文见 AP-DemInf-Zecai-Xie.pdf。main.tex 为入口，作者为 Zecai Xie。该文件用于课程报告，未提交会议。

## 编译

在 paper 目录运行以下命令。需要 TeX Live（含 latexmk、flushend、natbib、Times、plainnat）和 BibTeX。五张图均为 PDF，原文截图为位图，其余图形为矢量，编译无需 Python、GPU 或数据集。

    latexmk -pdf -jobname=AP-DemInf-Zecai-Xie -interaction=nonstopmode -halt-on-error main.tex

采用 [RSS 2026 官方 LaTeX 模板](https://roboticsconference.org/2026/docs/paper-template-latex.tar.gz)中的 IEEEtran.cls 和双栏设置。[论文格式说明](https://roboticsconference.org/2026/information/cfp/)。[原始 DemInf 论文](https://www.roboticsproceedings.org/rss21/p023.html)。图 1 左侧为 Hejna 等 RSS 2025 论文第 4 页 Fig. 1 局部截图，右侧为本文绘制的对比。图 2 为改进架构。图 3、图 4 使用本地实验生成。

## 数值复核

在 paper 目录运行，保持与 results 目录同级。Python 3.11，依赖 numpy 和 matplotlib。

    python audit.py
    python figures.py
    python supplement.py

- 表 I 对比 DemInf 和 AP-DemInf。表 II 与图 3 来自 ../results/ap_suite_v1/per_seed.csv。verified.csv 记录主实验 24 组原始文件路径。脚本逐一比对 200 回合的成功计数、Pearson r、入选名单及质量。主实验不含早期普通 reset 的 Can 68.5%。
- 表 III 使用 evidence/encoder_seeds.csv 的三个编码器种子。probes.csv 另存初版 seed 1 的诊断。脚本优先从本机 ../DIdata/runs/ap_suite_v1/probes/{group}/features.npz 重新拟合含截距的 OLS，亦可通过 AP_FEATURES 指定 probes 目录。压缩包不含原始动作和模型，离线时读取 ols/ 中保存的每条验证轨迹误差，可重算统计与配对 bootstrap，重新拟合 OLS 需要含目标动作的特征文件。非线性探针使用已保存的逐轨迹误差。此处的 bootstrap 仅用于初版单种子诊断。
- 图 4 根据 verified.csv 指向的逐轨迹分数计算。curves.csv 记录每条曲线的 244 个截点及种子间标准差。swaps.csv 中的 entered/exited 为相同任务、历史和种子下每种保留数量的新入选和退出轨迹。stability.csv 比较相同方法在不同种子下的筛选差异。两任务主实验保留 50%，Can 另有 20% 的策略测试。
- 表 IV 根据 evidence/history.csv 的四种窗口计算，探针统一去掉前七帧。evidence/budget.csv 为预算实验。表 V 和图 5 使用 evidence/per_seed.csv 的 H4 权重扫描。早期 H1 试验另见 ../results/ap_suite_v1/lambda_sweep.csv。另附单种子复现、时序、容量与原始输入诊断摘要。早期实验和主表有部分重用，不能累计为独立重复。
- 打包的 results 是论文复核用子集。完整训练实现与配置位于工程根目录。重做全部训练另需 RoboMimic 数据和仿真环境。

## 补充数据

supplement.py 复核 evidence/extra_trials.csv 中 51 个新增策略的 10,200 条回合记录，重新生成表 III–V 和图 5。与主实验 24 个策略合计 75 个策略，15,000 个评测回合。权重扫描中已有 16 个策略，新增 26 个，不能再次累计。归档含逐种子指标、逐回合结果和汇总表，不含新增模型权重与原始训练集。最终权重仍为 1。权重 10 的 Can 结果属于同一批种子上的探索性结果。

## 附录 A–E

第 1–7 页为正文，第 8 页为参考文献，第 9–14 页为附录。附录入口为 appendix/body.tex。预生成的图表与表格可直接编译。运行完上方三条 Python 命令后，可用以下命令重建附录图表。

    python appendix/plots.py
    latexmk -pdf -jobname=AP-DemInf-Zecai-Xie -interaction=nonstopmode -halt-on-error main.tex

- A 汇总复现配置、早期策略和图像试跑。独立的早期试验不并入正式统计。
- B 列出 25 种配置的 75 个策略，表格由 evidence/ 和 ../results/ap_suite_v1/per_seed.csv 生成。
- C 用 evidence/pairwise.csv 核算 126 对筛选集合的相似度。每个格子先在同种子内比较，再对 3 个比值取均值。
- D 用 evidence/per_seed.csv 和 encoder_seeds.csv 分析损失与探针。Square 时间三等分的策略误差来自 ../results/ap_suite_v1/square_diagnostic.json。
- E 使用早期评分、初始位姿、潜空间覆盖和低运动诊断记录。appendix/observations.npz 只含绘图用的派生初始位姿、标记与两段 RoboMimic 观测样例。extract.py 是可选的本地提取脚本，需要原始 HDF5 数据和早期筛选记录。无需执行此脚本即可重绘。

正文沿用原有图号，附录图为 Fig. 6–9，表为 Table VI–XII。使用或分享原始论文截图及数据集观测时请保留来源与引用。
