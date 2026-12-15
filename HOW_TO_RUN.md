# How to run

The code has three levels of use; start with A.

### A. Check the report's numbers and figures (no simulator, about 2 minutes)

All evaluation tables behind the report are in `results/` (index: `results/README.md`). Needs only `pandas`, `scipy`, `matplotlib`, `numpy`
(`pip install pandas scipy matplotlib numpy`); no MuJoCo, MyoAssist or GPU.

```bash
python scripts/pooled_analysis.py        # exact permutation tests, Holm, equivalence, noise budget -> results/analysis/*.csv, noise_budget.txt
python scripts/make_report_figures.py    # -> results/figures/final/*.png (figures of the report)
python scripts/check_report_numbers.py   # recomputes the numbers quoted in the report; prints how many agree (171 of 171)
python scripts/make_signal_figure.py     # -> results/figures/final/fig_signals.png (time-series figure, from results/mechanism/signal_trial)
```

### B. Run the simulation code locally (smoke test, one machine)

Needs the setup in the main `README.md` (MyoAssist clone + `uv`). A Stage-1 checkpoint (the trained human) is not in the repository because checkpoints are git-ignored;
train it with `scripts/ucloud/stage1.sh` (about 2.5 h on 96 cores) or ask the authors.

```bash
pytest                                                        # unit tests
SESSION=<stage-1 session> bash scripts/pilots/run_pilots.sh   # pilot checks, see scripts/pilots/README.md
python scripts/train_stage2.py --stage1-session <myoassist>/rl_train/results/train_session_<stamp> \
       --cond P2 --controller gru --seed 0 --smoke            # plumbing check: 256 steps
python scripts/train_stage2.py --stage1-session <...> --cond P2 --controller gru --seed 0 \
       --timesteps 10000000 --num-envs 32 --amp-lo 0.02 --amp-hi 0.06     # one real Stage-2 run (C2 + preview), 2-4 h
python scripts/eval_stage2.py --runs <run dir> --episodes 20 --terrain-seeds 1,2,3 --out eval_stage2   # held-out evaluation
```

`scripts/signal_trial.py` records the step-by-step signals of Fig. 7 (ankle angle true and received, command, preview) from final checkpoints; it needs the simulator and the Stage-2 run folders in MyoAssist's `rl_train/results/`.

`--cond P1|P2` selects without / with terrain preview, `--controller mlp|gru` selects C1 / C2 (`docs/controllers.md`).

### C. Reproduce all training runs of the report (UCloud, 64+ cores)

Every run needs 2-4 hours; the report used 136 runs. The complete command sequence, in the order we ran it:

1. `docs/ucloud.md` - workspace, `scripts/ucloud/setup_ucloud.sh`, Stage 1 (`stage1.sh measure`, then `stage1.sh full`).
2. Main grid (sensor levels x P1/P2 x C1/C2 x seeds): `STAGE1=<stage-1 session> bash scripts/ucloud/noise_grid.sh` (`DRY=1` only prints the job list).
3. Single-factor runs (preview range, noise / delay / dropout alone, GRU window and width): `EXPS="horizon factors gru dropout" bash scripts/ucloud/exp_grid.sh`.
4. Evaluation: `scripts/ucloud/eval_noise.sh` and `scripts/ucloud/eval_exp.sh` (they write the `stage2_eval.csv` files that are in `results/stage2_eval/`).
5. Analyses: `scripts/gru_ablation.py`, `scripts/hold_last_eval.py`, `scripts/rollout_log.py`, `scripts/rollout_events.py`, then level A above.
   Exact arguments of steps 2-5: `docs/experiments_round2.md`.

## Design and configuration files

| File | What it describes |
|---|---|
| `configs/experiments/p1c1.yaml`, `p1c2.yaml`, `p2c1.yaml`, `p2c2.yaml` | The four design cells (perception, controller, training settings). They document the design; the runs themselves are launched with the command-line flags above and these files are not read by the code. Their `stage1_config` entry is historical, the Stage-1 config actually used is `stage1_flat_final.json`. |
| `configs/experiments/stage1_flat_final.json` | MyoAssist training config of Stage 1 (used by `scripts/ucloud/stage1.sh`); `history/` and the older `stage1_flat_osl*.json` document the road to it. |
| `docs/architecture.md` | package layout, import rules, observation layout |
| `docs/controllers.md`, `docs/sensor_imperfections.md` | the C1 / C2 controllers, noise / delay / dropout model |
| `docs/design_decisions.md`, `docs/stage1_findings.md`, `docs/stage2.md` | agreed design choices and the evidence for them |
| `docs/ucloud.md`, `docs/experiments_round2.md` | how the runs were executed |
