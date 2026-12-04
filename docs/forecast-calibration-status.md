# Forecast calibration milestone

Status: preparation complete and verified; auction and combined-market replays pending.

A fresh shell confirmed `POWERSHELL_TELEMETRY_OPTOUT=1` and disabled startup
telemetry. The experiment uses the original Gurobi solver and rejects Python
network events. Security checks remain enabled.

The full-year fixed-forecast DA control reproduced. Recent DA calibration
increased DA-only net profit from EUR 1,514,951.67 to EUR 1,530,666.14:
EUR 15,714.47 (1.0373%). Matched July-August DA-only profit increased from
EUR 358,112.47 to EUR 359,803.24: EUR 1,690.77 (0.4721%). These are
historical development results; the five-variant auction and combined-market
replays have not run yet. Six annual months improved and six worsened;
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

Seventeen focused tests passed. The two-day default, 2 MWh recovery allowance,
IDA1 participation, README and settlement reconciliation edits remain unchanged.
The continuation goal and exact next commands are in
[the handoff](continuation-handoff.md).
