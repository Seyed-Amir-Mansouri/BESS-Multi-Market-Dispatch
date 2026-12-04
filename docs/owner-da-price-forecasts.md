# Day-ahead price forecasts for the shadow plan

The local forecast adapter produces the two-day price CSV used by the owner
planner. It uses the registered control's fixed first-day quantile fit and
its original second-day model. The first-day prices are the median of the
calibrated quantiles. The adapter verifies the training archive hashes, fit
audit, source fingerprints and research library versions before issuing
prices. Run it from the scientific environment in the repository root.

## Issue prices before the auction

Use the [ESIOS gate watch](fundamental-capture.md#monitor-a-live-decision-window)
to collect the first delivery day's demand, wind and solar receipts. Pass the
archive directory containing the verified response ZIPs.

Use the [OMIE receipt collector](omie-operator-receipts.md) to export recent
DA history, or stage a verified CSV with
`market,delivery_utc,status,price_eur_mwh,volume_report_issued_at,received_utc`.
Use `DA` and `cleared` for published prices, and keep the original publication
and receipt records. Include up to 14 days of historical reports needed by
the lag features after the frozen archive ends. The immediately preceding
delivery day needs a complete report available at the snapshot. Record one
publication time per report, with the original offset-aware receipt time for
each product. A revision qualifies once all of its products have arrived.
The adapter selects the latest complete report published and received before
the snapshot. It builds both target delivery calendars locally.

```powershell
.\.venv\Scripts\python.exe -m experiments.pilot_da_prices issue `
  --date 2027-03-01 --receipts runs/fundamental_capture/receipts `
  --recent-auctions runs/gate_inputs/omie-da-through-2027-02-28/auction-vintages.csv `
  --output runs/owner_pilot/2027-03-01-prices
```

The command publishes `forecasts.csv` and `evidence.json` together. The
evidence records the input snapshot, issuance timestamp, forecast hash,
archives, model fingerprints and runtime. Incomplete fundamentals, missing
prior-day clearing evidence, or an expired gate stop issuance. Preserve a new
directory for each vintage. Leave time to build and check the owner schedule
before the auction closes.

Pass the forecast CSV to `bess_optimizer.pilot plan --forecast` with the
site's asset configuration and opening charge estimate. Use the
[owner shadow workflow](owner-pilot.md) to review and settle the resulting
first-day plan. The two-day forecasts use calendar and lag features for the
second day and verified fundamental receipts for the first.

## Reproduce a historical decision

```powershell
.\.venv\Scripts\python.exe -m experiments.pilot_da_prices rehearsal `
  --date 2026-10-25 --output runs/owner_pilot/rehearsal-2026-10-25-prices
```

The command checks the first-day quantiles against the signed historical
preparation and the second-day values against the registered forecast rebuilt
from the original archives. Rehearsal timestamps are simulated from the
historical files and labeled in `evidence.json`. On 25 October the output
covers 100 decision-day and 96 second-day quarters. For a historical owner
plan, set `--as-of` to the issuance timestamp in the rehearsal evidence.
