# Forecast calibration milestone

Status as of 4 December 2026. Preparation and control smoke checks are complete. The annual auction and combined-market batch is in progress.

A fresh shell confirmed `POWERSHELL_TELEMETRY_OPTOUT=1` and disabled startup
telemetry. The experiment uses the original Gurobi solver and rejects Python
network events. Security checks remain enabled.

The full-year fixed-forecast DA control reproduced. Recent DA calibration
increased DA-only net profit from EUR 1,514,951.67 to EUR 1,530,666.14:
EUR 15,714.47 (1.0373%). Matched July-August DA-only profit increased from
EUR 358,112.47 to EUR 359,803.24: EUR 1,690.77 (0.4721%). These are
historical development results. Six annual months improved and six worsened;
October contributed EUR 12,542.86 of the annual gain.

DA, IDA2 and IDA3 preparation completed successfully. The original DA dispatch
reproduced exactly, including its annual cash; both intraday frozen forecast
sets matched. Prepared input and source hashes, artifact hashes and calibration
audits are saved in `runs/forecast_calibration_study/prepared/`.

| Market | Fixed median MAE EUR/MWh | Recent median MAE EUR/MWh | Fixed Q10-Q90 coverage | Recent Q10-Q90 coverage |
|---|---:|---:|---:|---:|
| DA | 20.9208 | 16.6233 | 54.53% | 70.80% |
| IDA2 | 8.5982 | 8.4610 | 78.61% | 78.84% |
| IDA3 | 9.0810 | 9.0876 | 79.36% | 79.44% |

Forecast error and coverage are statistical metrics; they do not establish
combined-market profit. IDA3 median error was slightly worse. Evaluate every
registered variant before drawing a trading conclusion.

## Replay checkpoints

Both auction smoke dates, 1–2 November 2025, reproduced the published control.
The 18 July 2026 combined-market smoke date reproduced the control under both
aFRR activation orders. The prepared manifest and all eight checked artifact
hashes matched. The smoke checkpoints are saved under
`runs/forecast_calibration_study/smoke/`.

Run the registered replay with four independent workers and one solver thread
per worker. Every completed delivery date is checkpointed. Repeat the command
after interruption with the same code and signed inputs.

```powershell
.\.venv\Scripts\python.exe -m experiments.forecast_calibration_batch --workers 4
```

The separate replay logs are in each date block. Older smoke and partial blocks
belong outside the `auctions` and `all_markets` result directories. The report
requires 365 unique annual dates and 62 unique combined-market dates for every
registered variant. The combined cash includes protected dispatch, capacity
receipts, activation receipts and metered costs.

```powershell
.\.venv\Scripts\python.exe -m experiments.forecast_calibration_report
.\.venv\Scripts\python.exe -m experiments.forecast_calibration_reference --mode auctions
.\.venv\Scripts\python.exe -m experiments.forecast_calibration_reference --mode all_markets --block-days 2
.\.venv\Scripts\python.exe -m experiments.forecast_calibration_reference --mode all_markets --block-days 2 --export-first
```

The linked references combine the registered quote opportunities under a
common calendar and window charge. They report feasible profit and a solver
upper bound. Small linked auction and reserve-eligible smoke cases verified both
the feasible schedule and the bound. Add `--prepare` to solve and checkpoint
links alongside the strategy replays. Use the same command without `--prepare`
after the strategy results finish to verify the shared reference against them.

Reproduce the annual one-day auction baseline to recover the full market
cash ledger and replay runtime. Run the summer one-day baseline in two disjoint blocks. The first
and last delivery dates use the two-day control's window opening and closing
charge. Interior dates use the original one-day schedule and reproduce its
settled net cash. Run the cross-policy report after the replay and hindsight
files are complete.

```powershell
.\.venv\Scripts\python.exe -m experiments.forecast_calibration_one_day_auctions --start 2025-11-01 --end 2026-04-30
.\.venv\Scripts\python.exe -m experiments.forecast_calibration_one_day_auctions --start 2026-05-01 --end 2026-10-31
.\.venv\Scripts\python.exe -m experiments.forecast_calibration_one_day --start 2026-07-01 --end 2026-07-31
.\.venv\Scripts\python.exe -m experiments.forecast_calibration_one_day --start 2026-08-01 --end 2026-08-31
.\.venv\Scripts\python.exe -m experiments.forecast_calibration_comparison
```

The [owner shadow workflow](owner-pilot.md) uses the existing two-day optimizer
for a configurable asset, checks input freshness and physical dispatch, and
supports local schedule and modeled clearing review. The [prospective pilot
window](pilot-validation-plan.md) is reserved before candidate selection.
Default promotion requires review of those results and owner approval.
