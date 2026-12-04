# Prospective replay runbook

The [frozen challenger](forward-horizon-selection.json) is cash-screened alignment of the second-day forecast. Compare it with the original two-day control and the one-day baseline over Spain's 1 March–31 May 2027 delivery dates. The replay uses the same asset, costs, power limits, physical recovery rules, market data and outer charge endpoints. Each policy carries its own feasible overnight charge. In the prospective run, every policy starts and finishes at the registered 20 MWh.

## Before the first gate

Verify the [protocol lock](forward-prospective-protocol.json) in the original scientific environment from the repository root.

```powershell
.\.venv\Scripts\python.exe -m experiments.forward_prospective --verify-protocol
```

The first decision is at 11:00 UTC on 28 February 2027. Preserve the existing lock, selection, signed preparation under `runs/forecast_calibration_study/prepared`, and the normalized historical inputs under `runs/two_day_results/inputs`. Preserve the historical comparison evidence referenced by the selection. The lock records the research code and optimizer library versions. Use `core.autocrlf=false` before checkout for a fresh reproduction since the fingerprints include file line endings. Reproduction requires the Gurobi environment used for the registered comparisons. Keep licensed data and operational archives in private storage.

### Input archive

Stage the following evidence in the input layout described in the [package runbook](pilot-replay-inputs.md). Keep timestamped source records and the mapping into the normalized CSVs so that receipts can be traced to the original archive.

- `omie.csv`, `esios.csv` and `mibgas.csv` extend the identically named historical archives without overlapping delivery keys. Keep intervening history for the rolling lag features. Include every evaluated DA and IDA1–3 delivery product, actual imbalance prices, and the 1 June DA grid for the final second-day forecast. Record the original volume report publication times for auction availability.
- `fundamental_vintages.csv` has `delivery_hour_utc,received_utc,indicator,value`. Include `demand_d1`, `wind_d1` and `solar_d1` for each evaluated delivery hour. Archive their original receipt times. Each first-day and IDA inference uses the most recent receipt strictly before its own gate. The second-day forecast uses the frozen calendar and previously published DA features. The fixed trees use the signed historical training and calibration windows.
- The package builder generates `market_availability.csv` with `date,continuous_available,continuous_reason,afrr_available,afrr_reason`. It includes each of the 92 dates once and derives eligibility from input completeness and public clearing verification.
- `continuous.zip` contains OMIE `trades_YYYYMMDD.version` tape members for each eligible date and its previous trading session. The replay limits fills using the registered tape participation, order timing, slippage and quote buffer. Preserve the tape versions used.
- For aFRR, include `reserve/market.csv` with public capacity awards and prices, plus historical activation values for the repeat-call guard. Use the columns in the existing `data/balancing.csv`. Include `reserve/activation.csv` with quarter-hour `delivery_utc`, and the public `afrr_activation_{up,down}_mwh`, `afrr_reserve_{up,down}_mw` and `afrr_energy_{up,down}_price` fields. Include `reserve/curves/afrr_curves_YYYY-MM-DD.xls` for every eligible date. The replay checks every directional award and requires both activation orders to pass the battery checks.
- `reserve/forecast/screen.json` records `train_end` as 30 April 2026, `calibration_end` as 30 June 2026 and `price_feature_cutoff` as `aFRR capacity`. Its `test_start` and `test_end` span the declared reserve dates. `reserve/forecast/intervals.csv` contains the registered capacity price quantiles for both directions, `delivery_utc`, and original `received_utc` strictly before the capacity gate. Collect these predictions at the gate using the frozen fit. An on-time timestamp claim in a CSV needs the supporting source record. Keep the forecast build and availability sign-off with the archive.

The [capacity evidence runbook](capacity-gate-evidence.md) shows how to verify the frozen fit, capture each day's forecasts before the cutoff and generate the replay-ready forecast directory from preserved source snapshots.
Use the [ESIOS receipt collector](fundamental-capture.md) to archive fresh demand, wind and solar responses, verify coverage by gate, and build the normalized fundamentals CSV.

Prospective interpretation depends on complete original receipt and publication provenance. The existing recovery and reserve stress models use earlier delivery dates with their registered publication delays for imbalance and system activation history. Keep first-issued values for those inputs and verify that the assumed delays hold. The replay models fills from tape data and battery response to public system activations. Owner settlements, orders, device telemetry and commercial onboarding require separate live validation.

## After the final delivery day and receipt of complete evidence

```powershell
.\.venv\Scripts\python.exe -m experiments.pilot_replay_inputs --source runs/forward_evidence --output runs/forward_input_archive
.\.venv\Scripts\python.exe -m experiments.pilot_replay_inputs --verify --output runs/forward_input_archive
.\.venv\Scripts\python.exe -m experiments.forward_prospective --extension runs/forward_input_archive --output runs/forward_prospective/2027-03_to_2027-05
```

These commands reject access to the reserved outcomes before the window closes in Spain. An interrupted replay can use the same command and exact inputs. The input and code fingerprints bind the checkpoint to its original replay. Use a fresh package and replay folder for a corrected snapshot.

The review artifacts include the per-policy daily ledger, coverage by date and number of overlapping delivery intervals, after-cost cash by market, worst days and worst-decile daily cash, monthly pairing, realized spread and availability breakdowns, and optimization runtime. Read `forecast_accuracy.csv` independently of the cash and capture results. Read `screen_decisions.csv` for the relative forecast cash tail and the dates when the screen retained the original forward forecast.

`hindsight.csv` gives a feasible profit floor and a price-relaxed upper bound for each scope and activation order. The two-day blocks use the shared opportunities and current policy's verified charge handoffs. The priced cut terms cancel across blocks. A time-limited solve can leave the exact hindsight profit unresolved; `performance.csv` reports the corresponding euro gap and capture interval. Each combined activation order lists the runtime of the shared replay. Benchmarks report the time spent in the current invocation, including time spent loading verified checkpoint blocks.

Use the [prospective review criteria](pilot-validation-plan.md) on the full window. Evaluate reserve eligibility and both activation-order cases separately. Review provenance, missing market dates, operational readiness and the owner decision before changing a default.

## Historical rehearsal

```powershell
.\.venv\Scripts\python.exe -m experiments.forward_prospective --rehearsal --output runs/forward_prospective_rehearsal/locked_workflow
```

The rehearsal uses 17–19 July 2026 and reproduces the signed two-day control for auctions and both combined activation orders. Its output exercises the daily cash checks, overnight handoffs, market-coverage checks, hindsight and report generation. Use its results for workflow verification. The reserved outcomes remain unopened throughout the rehearsal.
