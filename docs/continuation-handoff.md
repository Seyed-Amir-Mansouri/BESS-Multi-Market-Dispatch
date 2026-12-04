# Battery optimizer continuation

Updated: 4 December 2026.

The [owner shadow pilot](owner-pilot.md) is available for local review. The
[performance report](pilot-performance.md) compares the verified one-day and
two-day policies and registered challengers against their matched hindsight
references. Cash-screened second-day alignment increased net profit and the
worst-decile daily cash average in both historical windows. The [frozen challenger](forward-horizon-selection.json)
is reserved for the [March–May 2027 evaluation](pilot-validation-plan.md).
Review aFRR-eligible dates separately and preserve the original two-day default
pending the owner's decision after prospective validation.
The [prospective replay runbook](forward-prospective-replay.md) describes the
locked procedure, the required point-in-time archives and the historical
rehearsal. Use it to prepare data before the reserved decision gates.
The [owner delivery audit](owner-pilot.md#audit-a-completed-delivery-day)
checks actual site fill, meter and settlement files against the shadow plan.
Its [operator receipt inputs](owner-pilot.md#rebuild-public-prices-from-operator-receipts)
verify all declared auctions and both directions of the imbalance price ledger.
The [owner delivery monitor](owner-delivery-monitor.md) checks linked market
previews and flags missing evidence, current expiry and exceptions.
The [capacity evidence runbook](capacity-gate-evidence.md) covers pre-gate
forecast capture and verified export for the prospective aFRR comparison.
The [owner intraday workflow](owner-intraday.md) reviews IDA1–3 orders
against confirmed commitments and battery limits.
The [owner continuous workflow](owner-continuous.md) reviews live-book
snapshots with independent fill limits for working and proposed orders.
The [continuous position reconciler](continuous-position-reconciliation.md)
advances confirmed fills and working quantities between venue snapshots.
The [owner capacity workflow](owner-capacity.md) sizes aFRR offers from
pre-gate forecasts and checks working fills and activation stress.
The [owner balancing-energy workflow](owner-balancing.md) prices confirmed
awards at the backup and rolling deadlines and records delivery exceptions.
The [ESIOS receipt collector](fundamental-capture.md) preserves live input
responses and checks which forecast hours are available for each gate.
The [gate watch](fundamental-capture.md#monitor-a-live-decision-window)
records retries and measures how much time remains when a complete forecast
first becomes available to the operator.
The [day-ahead forecast adapter](owner-da-price-forecasts.md) uses archived
fundamentals and available clearing reports to produce the two-day forecast
CSV for the owner shadow plan.
The [OMIE receipt collector](omie-operator-receipts.md) archives DA and IDA
clearing reports with their observed receipt times and exports verified vintages.
The [IDA forecast adapter](owner-ida-price-forecasts.md) issues the signed
control's price and risk inputs for the three owner auction previews.
The [imbalance price archive](imbalance-recovery-receipts.md) provides
observed ESIOS receipt times for IDA recovery estimates.
The [public aFRR archive](afrr-market-receipts.md) provides observed capacity
price, assigned reserve and activation inputs for the owner and replay.
The [capacity issuance adapter](capacity-gate-evidence.md#capture-one-delivery-day)
uses the original OMIE, fundamental and aFRR receipts to produce and verify
the frozen forecast ZIP for the owner preview.
The [replay input package](pilot-replay-inputs.md) derives market eligibility,
verifies auction and fundamental coverage, and snapshots the replay evidence
after the reserved window closes.

## Goal

Deliver a review-ready improvement to the current two-day battery trading policy.
First complete the registered forecast-calibration study. Compare actual net
profit, downside, monthly consistency, corrective energy and solve time against
the unchanged control. Validate the candidate across DA, IDA1-3, continuous
intraday and aFRR capacity and energy wherever matched data exist. Then rebuild
the relevant hindsight reference before reporting a new capture percentage.

Success means a reproducible candidate that improves annual auction profit and
the combined-market validation, survives physical and independent-fill checks,
and has an acceptable loss profile. Report concentration of gains and losing
months explicitly. Reserve an unused evaluation period before further tuning;
historical development results alone do not justify promoting the default.
If the candidates fail these checks, retain the current default and document
the result. Do not promise a particular percentage of hindsight profit.

Work through substantial milestones without asking after every small step.
After calibration, use the existing continuation-value and coordination studies
to choose the next experiment from measured losses. Avoid an open-ended search:
finish each registered comparison, record the evidence and checkpoint a local
release before starting another study.

## Workspace and preservation

- Workspace: `C:\Users\appge\OneDrive - Delft University of Technology\Desktop\BESS Optimizer`.
- Use `.venv\Scripts\python.exe` for the scientific environment.
- Preserve the existing `bess_optimizer/reconcile_settlement.py` edits. Its SHA256
  is `006c3a3cf9af4272a6a7d6e023ce151ec12473d52c33850eec2394643620001f`.
- Keep two-day lookahead, the 2 MWh recovery allowance and IDA1 enabled by default.
- Keep logs and file reads focused. Keep files and commits free of assistant attribution.
- Do not update README claims or promote experimental settings without agreement.
- Local commits are authorized. Do not push without a new explicit request.
- Do not reset the workspace: its original HEAD is `27dc626`, while accumulated
  working files already include later releases. Its Git metadata is read-only.

The writable release checkout is
`C:\Users\appge\AppData\Local\Temp\bess-publication-_lt059y0\repository`.
Before use, verify that it exists and inspect its status. The latest published
commit is `508b7997d6f4422c9d256c950c36ad93945c9936` in
`https://github.com/Seyed-Amir-Mansouri/BESS-Multi-Market-Dispatch`.
Local-only diagnostic, recovery-budget and calibration commits follow it.
The release pointer and bundles are in the corresponding `runs/*/local_release.json`
and `runs/forecast_calibration_study/status.json`. Do not copy raw data or the
virtual environment into a release commit. Preserve the existing settlement
file in the workspace; do not silently include unrelated user changes.

## Baselines and completed work

Authoritative annual comparison: `runs/two_day_results/comparison.csv` and
`docs/two-day-results.md`, 1 November 2025-31 October 2026.

| Market set | Two-day default net EUR | Hindsight feasible-to-upper EUR | Capture |
|---|---:|---:|---:|
| DA | 1,514,951.67 | 1,765,364.55 | 85.8% |
| DA + IDA1-3 | 1,517,936.57 | 2,452,724.45-2,594,387.27 | 58.5-61.9% |
| Above + continuous + aFRR | 1,529,700.32 | 2,724,877.31-2,998,559.96 | 51.0-56.1% |

These annual replays have partial continuous and reserve coverage. They do not
show all markets observed simultaneously on every date. The July-August
validation has 62 continuous dates and 24 eligible aFRR dates. Public reserve
activation signals are replay assumptions, not evidence of live battery fills.

`docs/auction-gap-diagnostic.md` shows that perfect future auction information
under fixed DA decisions can improve the objective substantially. Its relaxed
incumbents are diagnostics, not executable strategy profit.

`docs/recovery-budget-results.md` records completed 4 and 6 MWh experiments.
The 6 MWh candidate gained EUR 3,081.74 (0.2030%) annually across the auctions,
and EUR 150.77 (0.0417%) in the combined-market summer validation. The latter
gain occurred on only two dates and was zero on aFRR-eligible dates. The default
therefore remains 2 MWh.

Per-market cash in a joint optimum is an allocation, not each market's separate
maximum. Judge capture on the matched total. When quotes or feasible actions
change, do not reuse an old restricted oracle as a global upper bound.

## Current study

Read `docs/forecast-calibration-plan.json`,
`docs/forecast-calibration-status.md` and `docs/improvement-milestone.md` first.
The plan was registered before execution. Five variants are current, DA recent,
IDA2 recent, IDA3 recent and all three recent corrections together.

Keep fitted predictor trees, second-day point forecasts, physical limits, costs,
risk weight, liquidity and reserve safeguards fixed. Use only confirmed outcomes
published strictly before the decision gate. Use the original Gurobi solver and
require the frozen control to reproduce. Both evaluation windows must share
their opening and closing charge with the control.

The earlier shell-startup blocker is resolved: the user set
`POWERSHELL_TELEMETRY_OPTOUT=1` before restarting. A fresh shell confirmed the
flag and disabled startup telemetry. The experiment also rejects Python network
events. Do not repeat the old configuration investigation or change approval
settings. Seventeen focused tests have passed.

Preparation completed successfully and its process exited with code 0. Both
control smoke checks passed on auction-only dates and a reserve-eligible date.
Current execution and reproduction commands are in
`docs/forecast-calibration-status.md` and `runs/forecast_calibration_study/status.json`.
The completed prepared directory has
`manifest.json`, `audit.json`, four DA CSVs, both stage pickle files,
`forecast_scores.csv` and `settings.json`. Absence of the manifest means that
preparation has not completed. `load_prepared()` checks input, source and artifact
hashes; do not bypass it or edit signed inputs after preparation.

The completed DA-only dispatch replay shows:

| Window | Fixed control EUR | Recent calibration EUR | Gain EUR | Gain % |
|---|---:|---:|---:|---:|
| Full year | 1,514,951.67 | 1,530,666.14 | 15,714.47 | 1.0373% |
| July-August, matched boundaries | 358,112.47 | 359,803.24 | 1,690.77 | 0.4721% |

These are DA-only development results. They are not combined-market results or
an approved default change. Six annual months improved and six worsened;
October contributed EUR 12,542.86 of the annual gain.

Forecast median MAE changed from 20.9208 to 16.6233 EUR/MWh for DA,
8.5982 to 8.4610 for IDA2, and 9.0810 to 9.0876 for IDA3. DA Q10-Q90
coverage rose from 54.53% to 70.80%. These statistics are not profit capture.

## Continue execution

First validate the prepared hashes with `load_prepared()` from
`experiments.forecast_calibration_study`; preparation does not need rerunning.
If preparation artifacts are missing and no process is active:

```powershell
.\.venv\Scripts\python.exe -m experiments.forecast_calibration_prepare --resume
```

The batch command replays all five registered variants with disjoint windows and
one solver thread per worker. Check its existing logs and dated checkpoints
before starting another process. Use the same command after interruption to
resume the same partition. The earlier smoke runs are stored separately.

```powershell
.\.venv\Scripts\python.exe -m experiments.forecast_calibration_batch --workers 4
```

For a manual annual block, use a separate run root when the registered batch
already owns these dates. The original smoke commands used the following form:

```powershell
.\.venv\Scripts\python.exe -m experiments.forecast_calibration_study --start 2025-11-01 --end 2025-12-31 --output runs/forecast_calibration_manual/auctions/nov_dec --resume
```

Complete the other annual blocks: January-February, March-April, May-June,
July-August and September-October 2026. Preserve overnight charge handoffs;
prepared DA plans already span the full evaluation window.

Example combined-market block:

```powershell
.\.venv\Scripts\python.exe -m experiments.forecast_calibration_study --mode all_markets --start 2026-07-01 --end 2026-07-07 --output runs/forecast_calibration_manual/all_markets/jul_01_07 --resume
```

Complete disjoint blocks through 31 August, checking both activation orders,
actual cash, independent fills, target reachability and reserve delivery.

After all 365 annual and 62 combined-market dates complete:

```powershell
.\.venv\Scripts\python.exe -m experiments.forecast_calibration_report
```

Report baseline, every variant, gains in euros and percent, downside and monthly
consistency. Rebuild matched hindsight comparisons before new capture claims.
Keep forecast MAE and uncertainty coverage distinct from financial capture.
Use the matched summer one-day baseline and hindsight commands in the status
file. The [owner shadow workflow](owner-pilot.md) has its own end-to-end test,
and the [prospective plan](pilot-validation-plan.md) reserves March–May 2027 for
the policy evaluation. Checkpoint the verified code and reports locally and
record the release hash and bundle.
