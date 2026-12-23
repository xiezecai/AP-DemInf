<h1 align="center">AP-DemInf<br>Action-Predictive State Embeddings for Robot Demonstration Curation</h1>

<p align="center">
  <a href="https://github.com/xiezecai">Zecai Xie</a><br>
  <em>Term paper for Communication Signal Analysis</em>
</p>

<p align="center">
  <a href="paper/AP-DemInf-Zecai-Xie.pdf"><strong>Paper (PDF)</strong></a> ·
  <a href="paper/main.tex">LaTeX</a> ·
  <a href="openx/algs/action_predictive_vae.py">Model</a> ·
  <a href="#main-results">Results</a> ·
  <a href="#reproduction">Reproduction</a>
</p>

**Can predicting actions help a robot choose better demonstrations?** AP-DemInf trains a state encoder to predict the demonstrator’s current action from four recent states. On RoboMimic Can, this raises policy success from **62.00% to 69.17%** against a matched four-frame baseline. On Square, the gain is only **0.33 percentage points**. Both policies learn from half of the available training demonstrations.

## Architecture

![AP-DemInf architecture showing the auxiliary action prediction head during training and the demonstration scoring pipeline](paper/architecture.png)

A robot can pass through the same pose while approaching an object and while moving away. Four consecutive states reveal the direction of motion. The auxiliary objective encourages the encoder to preserve that information.

1. **Learn the representation.** A [state VAE](openx/algs/action_predictive_vae.py) encodes the current state and three preceding states. A two-layer MLP predicts the seven-dimensional action from the 12-dimensional posterior mean.
2. **Rank demonstrations.** Discard the prediction head. Use the state and action embeddings with the [DemInf mutual information estimator](scripts/quality/quality_estimators.py) to score trajectories. Keep the top 135 of 270 training demonstrations.
3. **Train the policy.** Train a single-frame behavioral cloning (BC) policy on the selected trajectories. Only the curator uses state history.

$$
\mathcal{L}_{\mathrm{state}} =
\mathcal{L}_{\mathrm{rec}} + 0.05\,D_{\mathrm{KL}} + \lambda\,\mathcal{L}_{\mathrm{action}}
$$

The main experiments use $\lambda=1$. See the [comparison with DemInf](paper/comparison.pdf) and [training configuration](configs/quality/ap_suite.py).

## Main results

**RoboMimic Multi-Human · 50% retention · 3 training seeds · 200 rollouts per policy**

Success rates are means ± sample standard deviations across training seeds. Each row compares encoders with the same history length. H1 uses the current state alone and H4 uses four consecutive states. Differences are calculated before rounding.

| Task | History | Without action head (%) | With action head (%) | Change (pp) |
|:-----|:-------:|------------------------:|---------------------:|------------:|
| Can | H1 | 65.67 ± 4.19 | 67.33 ± 6.66 | +1.67 |
| Can | H4 | 62.00 ± 8.23 | **69.17 ± 5.51** | **+7.17** |
| Square | H1 | 21.50 ± 1.32 | 19.83 ± 5.35 | −1.67 |
| Square | H4 | 21.83 ± 2.75 | 22.17 ± 1.89 | +0.33 |

![Policy success for Can and Square across three training seeds](paper/success.png)

The action head improved agreement between demonstration scores and operator proficiency in all 12 matched comparisons. Policy success improved for all three Can H4 seeds, but the effect on Square varied by seed. With three seeds, the size of the gain remains uncertain.

[Per-seed results](results/ap_suite_v1/per_seed.csv) · [Aggregate statistics](results/ap_suite_v1/mean_sd.csv) · [Paired effects](results/ap_suite_v1/paired_seed_effects.csv)

<details>
<summary><strong>Ablations · action loss weight, history length and data budget</strong></summary>

![Sensitivity of reconstruction, action prediction, score correlation and policy success to the auxiliary loss weight on Can and Square](paper/sensitivity.png)

Increasing the action loss weight from 1 to 10 improved score correlation on both tasks. Mean policy success rose from 69.17% to 72.83% on Can and fell from 22.17% to 20.67% on Square. These exploratory comparisons reuse the same seeds as the main study.

- [Loss weight sweep](paper/evidence/per_seed.csv) — seven weights on both tasks, with three seeds per weight.
- [History length](paper/evidence/history.csv) — one, two, four and eight states on Can.
- [Data budget](paper/evidence/budget.csv) — 20% and 50% retention on Can.
- [Frozen encoder probes](paper/evidence/encoder_seeds.csv) — action prediction from held-out trajectories.

</details>

## Reproduction

### Verify the published results on CPU

Use Python 3.11. This path requires no training data, model checkpoints, simulator or GPU.

```bash
git clone https://github.com/xiezecai/AP-DemInf.git
cd AP-DemInf
python -m pip install numpy scipy matplotlib
python scripts/verify_results.py
MPLBACKEND=Agg python scripts/ap_analysis.py archive
```

The first script checks the archived files and rollout counts in [results/](results/). The second rebuilds the main tables and plots in `recomputed/`.

The paper covers **75 distinct policies and 15,000 rollouts** across the main study and ablations. The [24 main policies](paper/verified.csv) and [51 additional policies](paper/evidence/extra_trials.csv) are counted once each. The archive also contains earlier pilot runs, so its totals differ.

To audit the paper and regenerate its figures from the repository root, run the following in a clean checkout. These scripts update generated files under `paper/`.

```bash
cd paper
python audit.py
python figures.py
python supplement.py
python appendix/plots.py
cd ..
```

### Train and evaluate on GPU

Follow the [environment setup and simulator instructions](docs/REPRODUCE.md) for Linux or WSL2, Python 3.11, JAX with CUDA 12 and MuJoCo 2.1.0. Use the pinned [environment snapshot](docs/environment.txt) as a reference. Download the [RoboMimic Multi-Human low-dimensional datasets](https://robomimic.github.io/docs/v0.2/datasets/robomimic_v0.1.html) and place them at the following paths.

```text
DIdata/
├── can/mh/low_dim.hdf5
└── square/mh/low_dim.hdf5
```

From the repository root, convert both datasets and run the main study.

```bash
python scripts/build_robomimic_state.py --task can --root "$PWD/DIdata"
python scripts/build_robomimic_state.py --task square --root "$PWD/DIdata"
python scripts/ap_queue.py
```

Once the main queue completes, keep its checkpoints and probe features. Run the two supplementary stages in order.

```bash
bash scripts/ap_v2.sh && bash scripts/ap_v3.sh
```

New runs are stored under `DIdata/runs/ap_suite_v{1,2,3}/`. The published results stay in `results/` and `paper/evidence/`. The original study reused some pilot checkpoints. The release queue trains them in a common directory, so fresh runs may differ numerically.

## Acknowledgments and license

AP-DemInf builds on [Robot Data Curation with Mutual Information Estimators](https://www.roboticsproceedings.org/rss21/p023.html) by Hejna et al. (RSS 2025). The [upstream implementation](https://github.com/jhejna/demonstration-information/tree/232151defb258b5ceb0a6b62644574b57d981b58) is credited in the [upstream notes](docs/UPSTREAM.md).

Code is released under the [MIT License](LICENSE). Datasets, simulators and third-party assets retain their respective licenses.
