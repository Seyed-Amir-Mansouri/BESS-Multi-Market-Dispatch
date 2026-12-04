# Owner shadow workflow

Use the local pilot to prepare a two-day day-ahead dispatch plan for a Spanish mainland battery, review the first delivery day's schedule, and compare the modeled cash with cleared prices. The shadow workflow uses the owner's archived price forecasts. The existing research dashboard covers the historical day-ahead, intraday and reserve portfolios. The pilot has no market submission or battery control interface.

## Configure the asset and inputs

Use the scientific environment from the project directory. Install the package with the `analysis` extra for a fresh checkout. HiGHS supports the workflow locally. An explicitly selected Gurobi solver requires an available license.

Save an asset configuration using the same `battery`, `costs` and optional `auction_assumptions` objects as the backtest. The example uses asymmetric site power limits and a 2 MWh target at the end of the second day. Use the projected charge at the start of the first delivery day as `--opening-soc-mwh`, based on the site plan and commitments.

```json
{
  "battery": {
    "import_mw": 4,
    "export_mw": 3,
    "usable_mwh": 8,
    "charge_efficiency": 0.95,
    "discharge_efficiency": 0.95,
    "terminal_soc_mwh": 2
  },
  "costs": {
    "wear_eur_mwh_discharged": 3
  }
}
```

Supply a forecast CSV with `delivery_utc,received_utc,price_eur_mwh`. Archive each revision with its original receipt timestamp. Both timestamps require explicit UTC offsets. Include both consecutive Spanish delivery days and a finite forecast for every quarter-hour. The snapshot selects the newest eligible receipt per interval. When the clock changes, use the actual delivery calendar with 92 or 100 intervals on the affected day. The later planning day influences closing charge and stays out of the first-day export.

The command defaults to the current time. Use `--as-of` with a recorded timestamp to reproduce a historical decision. The default maximum forecast age is 24 hours. An operator can supply the applicable service threshold with `--max-forecast-age-hours`.

```powershell
.\.venv\Scripts\python.exe -m bess_optimizer.pilot plan `
  --asset-config data/asset.json --forecast data/forecast-vintages.csv `
  --delivery-date 2026-10-25 --as-of 2026-10-24T08:30:00Z `
  --opening-soc-mwh 3 --solver highs --adverse-price-eur-mwh 20 `
  --output runs/owner_pilot/2026-10-25.json
```

Stale, missing, ambiguous or late inputs stop the plan before publication. The command reconstructs state of charge from the schedule and checks power, usable energy, simultaneous charging and discharging, and terminal charge before writing the artifact. It records input hashes, asset settings, forecast receipt times, lookahead and runtime. Failed runs preserve the preceding artifact. Use a separate artifact name per delivery date and check the command's exit code before handing a new file to an operator.

For consecutive days in shadow operation, replace `--opening-soc-mwh` with `--prior-plan runs/owner_pilot/2026-10-25.json` when building the 26 October plan. Use a fresh two-day forecast and a new output file. The command checks the prior plan's delivery date, battery limits, charge path and closed auction gate against the new inputs. Keep the same asset configuration file. The result and `status` record the previous file's SHA-256 and the carried opening charge. Use `--opening-soc-mwh` to supply an updated projection based on site measurements and commitments.

## Review, monitor and settle

```powershell
.\.venv\Scripts\python.exe -m bess_optimizer.pilot dashboard --plan runs/owner_pilot/2026-10-25.json
.\.venv\Scripts\python.exe -m bess_optimizer.pilot status --plan runs/owner_pilot/2026-10-25.json
.\.venv\Scripts\python.exe -m bess_optimizer.pilot settle `
  --plan runs/owner_pilot/2026-10-25.json --clearing data/clearing.csv `
  --output runs/owner_pilot/2026-10-25-settlement.csv
```

The dashboard opens on `127.0.0.1:8502`. It shows forecast net cash, scheduled power, opening and closing charge, gate status and input freshness. Download the checked interval schedule as CSV. The optional price sensitivity moves purchase prices up and sale prices down by the supplied EUR/MWh amount. It holds the schedule fixed and reports the resulting net cash. Treat it as a scenario with a chosen shock size.

After the [matched portfolio comparison](forecast-calibration-status.md) finishes, add `--portfolio runs/forecast_calibration_study/portfolio_daily.csv` to review historical cash by market and cost, cumulative net profit, and the weakest delivery days. Select the market scope, policy and activation order separately. The dashboard checks that each daily market ledger adds back to its net result.

`status` returns JSON. Exit code 0 means the saved shadow schedule passes validation and its eligible forecast receipts are current before the gate. Exit code 2 reports a closed auction, a stale forecast or a future snapshot. Exit code 1 reports an input or validation error. An external monitor can alert on those results. After clearing, provide `delivery_utc,price_eur_mwh` for the whole scheduled day. The settlement command and dashboard value the planned quantities at that day's clearing prices under full shadow fills. The CSV preserves expected and clearing-valued interval cash. A meter and actual fills are required for an owner settlement reconciliation.

## Verification and site dependencies

The local release passed 441 tests. The wheel was built from the release checkout and checked with a synthetic forecast-to-schedule and clearing workflow and a consecutive-date charge handoff. The [matched historical performance report](pilot-performance.md) records portfolio net profit, market cash, downside, runtime and gaps to hindsight. The screened policy is frozen for the [prospective evaluation](pilot-validation-plan.md). The benchmark uses transaction and reserve activation replays.

Run the end-to-end fixture from the same checkout. It exercises an asymmetric battery on the long October delivery day, an ignored late forecast revision, a stale input, cash reconstruction, schedule validation and dashboard rendering.

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_owner_pilot -q
```

Historical portfolio risk and market coverage remain available in the existing replay dashboard and reports. The separate [prospective evaluation](pilot-validation-plan.md) governs policy review. A live site needs supply of point-in-time price forecasts, projected and metered state of charge, asset-specific wear and settlement treatment, and operational integration tests. Confirm rights for both use and redistribution of forecast and market data. See the [commercial validation notes](replay-guide.md#commercial-validation).

Intraday execution requires verified fills. For reserve, confirm capacity award feeds, site eligibility, activation receipt, reserve delivery measurements and settlement with the operator. Validate order handling and cancellation in the owner's approved environment before any market access or dispatch is connected.
