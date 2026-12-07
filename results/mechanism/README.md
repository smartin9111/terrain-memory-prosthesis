# Mechanism checks (hold-last-value repair, rollout logs)

Run on UCloud on the trained dropout-only policies (tag `fR`), not reproducible without the checkpoints:

```bash
python scripts/hold_last_eval.py ...     # test-time repair: replace a dropped channel by its last valid value (MYO_HOLD_LAST=flag|hidden)
python scripts/rollout_log.py ...        # per-step logs of one deterministic rollout per policy
python scripts/rollout_events.py ...     # event analysis of those logs (drop events vs. roughness, lag correlation)
```
Each script prints its arguments with `--help`. The summary tables are Table `hold` and the mechanism paragraph of the report.

Raw outputs (`hold_last/`, `rollout_log/{dropout,anticipation}/`, `analysis.txt`) were written on UCloud to `/work/ai3_test_train/`; copy the small `*.csv` / `*.txt` files here
(`results/mechanism/hold_last/`, `results/mechanism/rollout_log/`) before the workspace is deleted. Do not copy videos or checkpoints.
