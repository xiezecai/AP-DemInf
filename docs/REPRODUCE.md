# 复现指南

从项目根目录执行命令。归档结果与训练输出分别使用 `results/` 和 `DIdata/runs/`，复跑不会覆盖已发布的结果。

## 只重算报告中的表和图

Python 3.11 下运行以下命令，无需模型或模拟器。

```bash
python scripts/verify_results.py
python -m pip install numpy scipy matplotlib
MPLBACKEND=Agg python scripts/ap_analysis.py archive
```

重算脚本从逐回合 JSON 与评分 CSV 汇总策略成功率和 Pearson r，从保存的验证结果与探针汇总读取其他指标。输出在 `recomputed/`。该操作不重新训练模型。论文表格和图片来源见[结果索引](../results/README.md)。

## 从训练数据复跑主实验

实验环境为 Ubuntu 22.04 / WSL2、Python 3.11、JAX CUDA 12 和 MuJoCo 2.1.0。完整版本记录见 [environment.txt](environment.txt)。这是运行环境快照，其中含上游 editable 安装记录，不要直接用它覆盖本项目。建议在独立环境中安装，避免其他 openx 包干扰。

```bash
conda create -n ap-deminf python=3.11 -y
conda activate ap-deminf
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pip install "jax==0.4.37" "jaxlib==0.4.36" "jax-cuda12-plugin[with-cuda]==0.4.36" "jax-cuda12-pjrt==0.4.36" "orbax-checkpoint==0.11.5"
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install "Cython==0.29.37" "mujoco-py==2.1.2.14" numba
```

按[上游说明](UPSTREAM.md)准备旧版 MuJoCo 二进制文件至 `~/.mujoco/mujoco210`，安装系统依赖。下列命令固定模拟器源码版本并应用随库提供的 Python 3.11 兼容补丁。

```bash
sudo apt install build-essential libosmesa6-dev libgl1-mesa-glx libglfw3 patchelf
mkdir -p vendor
git clone https://github.com/ARISE-Initiative/robosuite.git vendor/robosuite
git -C vendor/robosuite checkout d9baa17d5328d7b0ec15ecda54c76c61bb983124
git -C vendor/robosuite apply ../../docs/robosuite-py311.patch
git clone https://github.com/ARISE-Initiative/robomimic.git vendor/robomimic
git -C vendor/robomimic checkout 62ed2de905caeb9133136e4d14d810a8b6baa96c
python -m pip install --no-deps -e vendor/robosuite -e vendor/robomimic
export PYTHONPATH="$PWD"
export LD_LIBRARY_PATH="$HOME/.mujoco/mujoco210/bin:${LD_LIBRARY_PATH:-}"
export MUJOCO_PY_FORCE_CPU=1
python -c 'import jax, mujoco_py, robosuite, robomimic; print(jax.devices())'
```

下载 [RoboMimic MH 数据](https://robomimic.github.io/docs/v0.2/datasets/robomimic_v0.1.html)。状态文件的下载地址和 SHA-256 记录在 [Can 数据清单](../results/can_baseline/summary.json)。文件结构如下。

```text
DIdata/
  can/mh/low_dim.hdf5
  square/mh/low_dim.hdf5
  can/mh/image.hdf5      # 仅图像实验需要
```

若已有数据，可将根目录下的 DIdata 链接到自己的数据目录。建议使用新的运行目录，避免读入其他实验的 checkpoint。主实验需要先转换两份状态数据。

```bash
python scripts/build_robomimic_state.py --task can --root "$PWD/DIdata"
python scripts/build_robomimic_state.py --task square --root "$PWD/DIdata"
python scripts/ap_queue.py
```

发布版队列从 seed 1 开始建立八组内部对照，之后运行冻结探针、Square 诊断、seed 2/3、Can 单帧 λ 消融和汇总。原实验曾分批执行并复用旧 checkpoint，发布版统一了输出目录。运行状态见 `DIdata/runs/ap_suite_v1/status.txt`。中断后使用同一命令重启，已完成的训练按 checkpoint 跳过，未完成的评测从该组首回合重新开始。数据流顺序及不同设备的数值差异可能影响结果。

## 复跑论文补充实验

在同一训练环境和仓库根目录中，等待主队列成功结束后依次执行。保留前一阶段产生的模型、评分、日志和探针特征。

```bash
bash scripts/ap_v2.sh && bash scripts/ap_v3.sh
```

第二阶段运行 Can 窗口、预算和部分权重实验，第三阶段补齐 Can 与 Square 的权重扫描。日志分别位于 `DIdata/runs/ap_suite_v2/queue.log` 和 `DIdata/runs/ap_suite_v3/queue.log`。两个阶段均从第一阶段加载对应种子的动作编码器。请使用全新的运行目录，避免混用早期实验和发布版的路径。

仅复核论文无需运行训练队列。请按[论文说明](../paper/README.md)使用归档数据。

## 代码入口

- [状态 VAE 与动作预测头](../openx/algs/action_predictive_vae.py)，[历史掩码](../openx/data/temporal.py)，[训练配置](../configs/quality/ap_suite.py)。
- [评分](../scripts/quality/quality_estimators.py)，[轨迹筛选及训练](../scripts/ap_train.py)，[仿真评测](../scripts/ap_eval.py)。
- [冻结探针](../scripts/ap_probe.py)，[Square 诊断](../scripts/ap_square.py)，[统计与绘图](../scripts/ap_analysis.py)。
- 早期实验保留在 scripts 中，包括 run_can_temporal.sh、run_can_image_paper.sh、run_square_state.sh 等。部分历史脚本依赖先前生成的中间文件，主实验请使用 ap_queue.py。

发布前已用现有环境验证归档重算。未在空白机器上完整重装或重跑多小时训练。
