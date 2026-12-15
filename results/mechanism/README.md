# Mechanism checks (hold-last-value repair, rollout logs)

Evaluation-only analyses of the trained dropout-only policies (tag `fR`, P2, seeds 0-3, last checkpoint) and, for the anticipation check, the 16 C1/C2 P2 policies at N1.

| Folder | Content | Script |
|---|---|---|
| `hold_last/hold_last_summary.{txt,csv}` | Table `hold` of the report (mean, SD, paired change, permutation p) | `scripts/hold_last_eval.py` |
| `hold_last/{none,flag,hidden}/stage2_eval.csv` | per policy and terrain map: `none` = as trained, `flag` = last value kept, validity bit 0, `hidden` = last value kept, bit 1 | `scripts/hold_last_eval.py` |
| `rollout_log/dropout/` | per-step logs (`*_ts<k>.csv`, terrain map k) of the prosthesis command and the dropout mask; `analysis.txt/csv` = per-policy statistics (command size and change, change at dropout events, lag correlation with roughness), `events_*.csv` = event study | `scripts/rollout_log.py`, `scripts/rollout_events.py` |
| `signal_trial/` | per-step signals of the N2 policies with preview, seed 0 of C1 and C2, terrain map 3, five episodes each: command, prosthetic ankle angle (true, received, validity flag), foot force, missing channels, preview spread in metres; source of Fig. 7 of the report | `scripts/signal_trial.py` (needs the simulator), `scripts/make_signal_figure.py` |
| `rollout_log/anticipation/` | the same logs without dropout (16 policies) for the "does the command anticipate the terrain" check | same |

Units: in the `rollout_log` files `roughness_ahead` is in units of 0.1 m (the preview observation is normalised by 0.1 m), so 0.01 is 1 mm; the `signal_trial` files give the spread in metres.

Reading note: the `none` rows use 10 episodes on each of 3 terrain maps and an unseeded dropout mask, the main tables (`stage2_eval/eval_exp/fR_*`) use 20 episodes per map.
The absolute values therefore differ by up to about 50 steps (C1: 569 vs 518); compare the repair rows only with the `none` row of the same table, as the report does.
The raw `extra_run.log` of the UCloud job is not kept (it only contains progress output).
