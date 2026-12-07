# results/ - everything behind the report "Terrain Preview vs. Controller Memory"

Everything here is small (about 7 MB), text or PNG. Raw run folders, checkpoints (`*.zip`, `*.pt`) and videos are **not** committed (see `.gitignore`).
The measure everywhere is *steps survived* (of 1000 control steps) on random 6 cm terrain at the last checkpoint (10,010,624 steps), the unit of analysis
is the **training seed**, and `N0/N1/N2` (report) = sensor levels `0/P/Q` (code, folder names).

## Layout

| Folder | Content | Produced by |
|---|---|---|
| `stage2_eval/eval_noise_r/<level>_<mlp\|gru>/stage2_eval.csv` | main grid: 3 sensor levels x P1/P2 x C1/C2, seeds 0-3 (P2 at N1/N2: seeds 0-7), 5 terrain families / amplitudes, 3 terrain maps x 20 episodes per policy | `scripts/eval_stage2.py` |
| `stage2_eval/eval_exp/<tag>_<mlp\|gru>/` | single-factor runs: `hz1..hz4` preview range, `fN/fD/fR` noise / delay / dropout alone, `g8_32 g32_32 g16_16 g16_64` GRU window / hidden size | `scripts/ucloud/exp_grid.sh` + `scripts/eval_stage2.py` |
| `checkpoint_sweep/` | the main grid evaluated at 8 checkpoints (seeds 0-3), for the convergence analysis | `scripts/eval_stage2.py --ckpts 8` |
| `gru_ablation/{none,repeat,shuffle,zero}/` | test-time window ablation of the 8 C2/P2 policies at N1 (+ `ablation_*.txt/png`) | `scripts/gru_ablation.py` |
| `analysis/` | pooled factorial tests, robustness, equivalence tests, noise budget, learning-curve points | `scripts/pooled_analysis.py` (see below) |
| `figures/final/` | the figures of the report (`fig_system`, `fig_stage1`, `fig_memory_effect`, `fig_range_factors`, `fig_mechanism`, `fig_learning`, `fig_forest`) | `scripts/make_report_figures.py` |
| `figures/source/` | `system_frame.png`: one rendered frame (C1/P2, random 6 cm) used in `fig_system` | - |
| `figures/seed_level/` | per-seed figures and tables of every group comparison (`c1_vs_c2_*`, `horizon_*`, `factors_*`, `gru_settings`, `reward_*`, `seed_stats.txt`) | `scripts/compare_groups.py`, `scripts/seed_stats.py`, `scripts/plot_noise.py`, `scripts/summarize_results.py` |
| `inventory/` | which run belongs to which group (`inventory.csv/md`, `groups.md`) | `scripts/summarize_results.py` |
| `mechanism/` | test-time hold-last-value repair and rollout logs (see its README) | `scripts/hold_last_eval.py`, `scripts/rollout_log.py`, `scripts/rollout_events.py` |
| `stage1/` | Stage-1 (human walking) gate results | `docs/stage1_findings.md` |

## Reproduce

```bash
python scripts/pooled_analysis.py          # about 1 min; writes results/analysis/*.csv, noise_budget.txt
python scripts/make_report_figures.py      # writes results/figures/final/*.png
```
Neither needs MuJoCo or a GPU (pandas, scipy, matplotlib). The tables in `stage2_eval/` come from the evaluation on UCloud (`docs/ucloud.md`, `docs/experiments_round2.md`).

## Report table / figure -> source

| Report | Source |
|---|---|
| Pairwise contrasts table (exact p, Holm) | `analysis/key_contrasts.csv`, `analysis/window_ablation_paired.csv` |
| Fig. Stage-1 validation | `stage1/eval_final/02`, `03a` |
| Table `main` (grid), Fig. memory effect | `stage2_eval/eval_noise_r`, `figures/final/fig_memory_effect.png` |
| Table `stats` (key comparisons, Holm) | `figures/seed_level/c1_vs_c2_*.txt`, `seed_stats.txt` |
| Table `robust`, pooled analysis paragraph | `analysis/factorial_results.csv`, `sensitivity_results.csv`, `checkpoint_sweep_memory.csv`; `figures/final/fig_forest.png` |
| Table `range`, Fig. range / factors (a) | `stage2_eval/eval_exp/hz*`, `figures/seed_level/horizon_*.txt` |
| Table `factors`, Fig. range / factors (b) | `stage2_eval/eval_exp/f{N,D,R}_*`, `figures/seed_level/factors_*.txt` |
| Table `gru`, equivalence statements | `stage2_eval/eval_exp/g*`, `analysis/equivalence_results.csv`, `figures/seed_level/gru_settings.txt` |
| Table `ablation` | `gru_ablation/`, `inventory/gru_window.txt` |
| Convergence paragraph | `checkpoint_sweep/`, `analysis/checkpoint_sweep_memory.csv` |
| Noise budget (variance components, detectable difference) | `analysis/noise_budget.txt` |
| Consistency check of every quoted number | `scripts/check_report_numbers.py` -> `analysis/report_number_check.txt` (164 of 164 agree) |
| Fig. learning | `analysis/learning_curve_points.csv` (training reward at 25/50/75/100 %, from the training logs) |
| Table `hold`, Fig. mechanism | `mechanism/hold_last`, `mechanism/rollout_log` |
| Table `speed` | measured training speed, `docs/ucloud.md` |

## Caveats

* All Stage-2 runs and their groups are listed in `inventory/inventory.csv` (some are earlier pilots with other tags, e.g. `cmp`); the hold-last baseline in `mechanism/` was evaluated with its own episodes, so compare **within** that table only.
* `analysis/learning_curve_points.csv` holds the summary values of the training reward curves (the full `train_log.json` files are on UCloud, not here).
* Only 3 terrain maps per policy: about 90 % of the variance of a policy's mean is evaluation noise (`analysis/noise_budget.txt`).
