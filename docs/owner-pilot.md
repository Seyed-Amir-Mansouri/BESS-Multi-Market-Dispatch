# Owner backtests and dispatch review

## Start the dashboard on Windows

Install Python 3.11 or newer and extract the repository to a writable folder.
Double-click **Launch Dashboard.bat** in that folder. It creates a local
environment, installs the dashboard packages, and opens the ready dashboard
in your default browser. First-time setup requires internet access. Keep the
launcher window open while you use the dashboard. Close it when you finish.
The model files, market archives and saved reports are stored locally.

## Run a backtest for an owner’s battery

Start the local dashboard with the analysis dependencies installed.

```powershell
.\.venv\Scripts\python.exe -m bess_optimizer.pilot dashboard
```

In **New backtest**, select day-ahead only, day-ahead plus IDA1–3, or add continuous intraday, aFRR capacity and balancing energy, or both to the four auctions. Enter the battery’s usable energy, charge and discharge power limits, efficiencies, opening and closing charge, and flat tariffs, taxes, fees and wear costs. Select inclusive delivery dates in mainland Spain. The dispatch commits one day at a time with a two-day lookahead. The final lookahead needs one more day of market inputs.

**Local CSV archives** accepts the project’s OMIE auction, ESIOS forecast and imbalance, and MIBGAS index CSV formats. **Check archive dates** lists uninterrupted windows of eligible delivery days for the selected configuration. The date check uses real market products, including clock changes and the IDA3 afternoon session. **Download from market sources** uses the existing OMIE, ESIOS and MIBGAS adapters. Set `ESIOS_API_KEY` in the dashboard’s environment for new downloads. **Download and check dates** prepares data without fitting and running the backtest. The next run uses cached downloads for the same dates. Select **Refresh previously downloaded data** to request updated source files. The run needs enough confirmed history for training and calibration. Older OMIE files may require a local archive. Source access and data-use terms apply to any downloaded or supplied archive. [OMIE files](https://www.omie.es/en/file-access-list) · [ESIOS API access](https://www.esios.ree.es/es/pagina/api) · [ESIOS data terms](https://www.esios.ree.es/es/aviso-legal-y-politica-de-privacidad)

### Data access for continuous intraday and aFRR

- **API token.** Open ESIOS and select **Solicitud de Token** to request your personal token. Set `$env:ESIOS_API_KEY = "your-token"` in PowerShell, then launch the dashboard from that same window. API credentials are used by the download tools and stay out of exported requests. [ESIOS token instructions](https://www.esios.ree.es/es/pagina/api)
- **Continuous intraday.** Download OMIE’s original transaction ZIPs and enter the path to one ZIP or a folder of monthly ZIPs. Every delivery day needs both its own session and the preceding session. The backtest uses Spanish mainland prints with verified time formatting. [OMIE transaction files](https://www.omie.es/en/file-access-list?realdir=trades)
- **aFRR.** Enter the ESIOS balancing CSV and a folder containing dated `afrr_curves_YYYY-MM-DD.xls` files. You can also enter a separate system activation CSV. The dashboard’s **Data access and API setup** section includes the commands to fetch these files. Install the `afrr` extra for the Excel reader. Use **Check selected dates** to verify the two public capacity directions, activation data, matched curve clearing and earlier history. A reserve backtest requires at least one verified date. Days without verified reserve evidence use the other selected markets, and the results list the reason for each unavailable date. [ESIOS offer curves](https://www.esios.ree.es/es/curvas-de-ofertas)

Use **Prepare request for review** to export the configuration for an assisted backtest. The receiver can replace CSV paths with their own authorized copies. Relative paths in a request are resolved from that request’s folder. Set `inputs` to `null` to use the download adapters.

```powershell
.\.venv\Scripts\python.exe -m bess_optimizer.pilot backtest `
  --request backtest-request.json --output runs/owner_backtests/example
```

The results include total and market-level cash, traded energy, the euro gap and percentage of matched hindsight, monthly results, downside, and the interval dispatch and charge trajectory. The summary records the battery’s evaluation dates, publication cutoffs, runtime and input checksums. The request, schedule and cash ledgers can be downloaded from the dashboard. Cash is modeled after configured variable charges. Fixed costs, capital costs and project financing are outside this calculation.

Use **Profit and downside** to compare cumulative and daily cash, monthly performance for runs spanning multiple months, and cash contributions by market. In **Battery schedule**, select a delivery date to see stored energy, charging and discharging against the configured limits, and any aFRR capacity awarded that day. Schedule times follow mainland Spain’s clock. Hover for values, drag to zoom, and use the chart toolbar’s camera icon to save an SVG.

The owner runner refits the quantile forecasters on the selected archives and applies the pilot’s two-day cash screen at EUR 12.50/MWh of usable energy. Auction configurations use sequential gates, conservative fills and a final two-hour charge recovery window. Continuous intraday uses recent trades and a EUR 2/MWh slippage assumption. Models use confirmed clearing publications for gate-sensitive inputs and the supplied delivery-stamped D+1 fundamental forecasts. Original forecast receipt vintages require external verification. The reserve forecaster uses a three-day publication buffer for delivery-stamped capacity observations. The reserve replay models whole-MW awards against verified public curves, applies repeated-call battery protection and checks both directions of activation ordering. The main result uses import-first activation and the daily ledger also reports export-first cash. Live market qualification and actual operator settlement require separate validation.

For day-ahead, perfect foresight optimizes the full date range with the same opening and closing charge. For the other scopes, the daily hindsight comparison shares the strategy’s overnight handoffs, fees, liquidity limits and recovery window and uses only the selected markets with coverage on that day. It can choose when to make same-direction recovery inside that window. When the solver returns a bound, the lower end uses the best verified schedule and the upper end uses the full-scope solver’s bound. The lower end can use the verified strategy schedule, or a hindsight schedule with continuous orders switched off, if either earned more than the full solver’s incumbent. The daily ledger identifies which schedule was used. Market percentages compare cash allocations against the chosen feasible schedule for positive reference cash. A zero filled volume and a missing dataset are shown separately.

## Update and retrain forecasters

Open **Forecasters** to see when the latest version was trained and which
delivery dates it used. Select the historical range and click **Update and
retrain forecasters**. The update checks the configured local CSVs and the
previous saved archive, requests missing observations from OMIE, ESIOS and
MIBGAS, and fits through the latest complete dates available. Leave an archive
field blank to start with the saved archive, or to request the full selected
history when no local copy exists. Clearing **Download missing data** uses
the supplied local data. The results list complete and missing dates by
source, including provider errors and instructions for retrying.

The update trains the day-ahead and IDA1–3 price models and can include both
aFRR capacity price models. Continuous intraday uses recent trades during
each backtest. The continuous trade ZIPs and aFRR offer curves are supplied
through **Market data** for backtests that need them.

The completed version saves its model files, input checksums and data
snapshots under \`runs/owner_forecasts\`. **New backtest** can reuse those
archives and a saved model version. A backtest using a saved model must start
after its calibration cutoff and use matching training inputs. Select
**Fit for these backtest dates** for an earlier evaluation window or a
different historical archive.

## Review a dispatch plan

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

The [day-ahead forecast adapter](owner-da-price-forecasts.md) turns verified ESIOS receipts and recent DA auction history into this CSV using the registered two-day control fit.
Use the [frozen challenger review](owner-da-price-forecasts.md#review-the-frozen-challenger)
to compare the two day-ahead schedules at the same owner decision snapshot.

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

Use the [intraday review workflow](owner-intraday.md) to prepare IDA1–3 shadow orders using the confirmed energy position and reserve awards.
Use the [continuous review workflow](owner-continuous.md) between auction gates with a timestamped displayed book and working order quantities.
Use the [capacity review workflow](owner-capacity.md) after IDA1 to check aFRR offers against site qualification, activation history and working fills.
Use the [balancing-energy review workflow](owner-balancing.md) for backup and rolling quotes once capacity awards are confirmed.
Use the [forecast gate watch](fundamental-capture.md#monitor-a-live-decision-window) to measure pre-gate ESIOS input coverage and review missing forecast hours.

## Review, monitor and settle

```powershell
.\.venv\Scripts\python.exe -m bess_optimizer.pilot dashboard --plan runs/owner_pilot/2026-10-25.json
.\.venv\Scripts\python.exe -m bess_optimizer.pilot status --plan runs/owner_pilot/2026-10-25.json
.\.venv\Scripts\python.exe -m bess_optimizer.pilot settle `
  --plan runs/owner_pilot/2026-10-25.json --clearing data/clearing.csv `
  --output runs/owner_pilot/2026-10-25-settlement.csv
```

The dashboard opens on `127.0.0.1:8502`. It shows forecast net cash, scheduled power, opening and closing charge, gate status and input freshness. Download the checked interval schedule as CSV. The optional price sensitivity moves purchase prices up and sale prices down by the supplied EUR/MWh amount. It holds the schedule fixed and reports the resulting net cash. Treat it as a scenario with a chosen shock size.

Add `--portfolio runs/forecast_calibration_study/portfolio_daily.csv` from the completed [matched portfolio comparison](forecast-calibration-status.md) to review historical cash by market and cost, cumulative net profit, and the weakest delivery days. Select the market scope, policy and activation order separately. The dashboard checks that each daily market ledger adds back to its net result.

`status` returns JSON. Exit code 0 means the saved shadow schedule passes validation and its eligible forecast receipts are current before the gate. Exit code 2 reports a closed auction, a stale forecast or a future snapshot. Exit code 1 reports an input or validation error. An external monitor can alert on those results. After clearing, provide `delivery_utc,price_eur_mwh` for the whole scheduled day. The settlement command and dashboard value the planned quantities at that day's clearing prices under full shadow fills. The CSV preserves expected and clearing-valued interval cash. A meter and actual fills are required for an owner settlement reconciliation.

Use the [delivery monitor](owner-delivery-monitor.md) to review linked
auction, continuous and aFRR evidence together and alert on current decisions.

## Audit a completed delivery day

The **Delivery audit** dashboard tab and `audit-delivery` command use the same site evidence and cash calculation. Keep each CSV with the source exchange, meter or operator record. Use offset-aware quarter-hour start times and a complete Spanish delivery day in each file, including the 92 or 100 quarters on clock-change days.

- **Prices** use `delivery_utc,price_eur_mwh,imbalance_up,imbalance_down`. The first price is the day-ahead clearing price. An imbalance price may be blank when the recorded deviation never uses that direction in the interval.
- **Fills** use `delivery_utc,market,scheduled_mwh,trade_eur,fee_eur,qualifying_sale_eur`. Provide one row per quarter for each declared market, including zero rows with no fills. Use `DA`, `IDA1`, `IDA2`, `IDA3` or `Continuous`. Positive scheduled energy is a net sale. Record gross signed trade cash before fees and revenue tax, fees as positive charges or negative credits, and gross positive qualifying sale revenue for the configured levy. DA trade cash must agree with the filled quantity at the DA clearing price. Supply the actual executed trade cash for IDA1–3 and continuous trading.
- **Meter** uses `delivery_utc,imported_mwh,exported_mwh,opening_soc_mwh,closing_soc_mwh`. Supply nonnegative directional energy at the grid meter and independently measured usable charge at both ends of each interval. Use a meter dedicated to the battery or an independently validated battery allocation.
- **aFRR statement** uses `delivery_utc,imbalance_adjustment_mwh,reserve_eur,activation_eur,afrr_penalties_eur`. Include it when aFRR was settled. Use the operator's signed imbalance adjustment, capacity and activation cash, and nonnegative penalties. The audit applies the supplied values and retains them by interval. Award, activation and penalty verification still depends on the operator's evidence.

```powershell
.\.venv\Scripts\python.exe -m bess_optimizer.pilot audit-delivery `
  --plan runs/owner_pilot/2026-10-25.json --prices data/delivered-prices.csv `
  --fills data/delivered-fills.csv --meter data/battery-meter.csv `
  --markets DA IDA1 IDA2 IDA3 Continuous --reserve data/afrr-statement.csv `
  --output runs/owner_pilot/2026-10-25-delivery-audit.json
```

By default the command expects only DA fills. Declare every energy market in the source ledger and include aFRR evidence for any delivered reserve. The report itemizes modeled cash for that scope, including imbalance, scheduled import charges, metered grid and energy charges, and quarter-hour wear under the configured costs. The cleared shadow comparison keeps its original modeled fills. Its cash difference includes any changes in carried charge. Compare the reported opening and closing differences before drawing conclusions about strategy performance or reconciling an invoice.

The audit checks charge bounds and whether recorded imports and exports fit within the quarter-hour power limits. It checks consecutive charge readings and implied charge movement using the configured efficiencies. The default **0.05 MWh** allowance applies to charge balance and handoff residuals. Set `--soc-tolerance-mwh` from the site's measurement precision. Quarter-hour records only support interval-level physical checks. The JSON preserves source hashes and separate flags by interval. Exit code 0 means the checks pass. Exit code 2 writes an audit with physical exceptions for review. Exit code 1 leaves the previous report intact when input evidence is invalid or incomplete.

### Rebuild public prices from operator receipts

For a completed day, select one [verified OMIE receipt](omie-operator-receipts.md)
per declared auction and point to the [ESIOS imbalance archive](imbalance-recovery-receipts.md).
The command checks each auction's trade cash against its clearing price,
including IDA1–3. Cancelled or ineligible products must have zero fills and
trade cash. Both imbalance directions must be available for every quarter.

```powershell
.\.venv\Scripts\python.exe -m bess_optimizer.pilot audit-delivery `
  --plan runs/owner_pilot/2026-11-30.json --markets DA IDA1 IDA2 IDA3 Continuous `
  --omie-receipt DA 'data/receipts/DA/<receipt-hash>.zip' `
  --omie-receipt IDA1 'data/receipts/IDA1/<receipt-hash>.zip' `
  --omie-receipt IDA2 'data/receipts/IDA2/<receipt-hash>.zip' `
  --omie-receipt IDA3 'data/receipts/IDA3/<receipt-hash>.zip' `
  --imbalance-archive runs/imbalance_receipts --receipt-cutoff 2026-12-04T05:00:00Z `
  --fills data/delivered-fills.csv --meter data/battery-meter.csv `
  --reserve data/afrr-statement.csv --output runs/owner_pilot/2026-11-30-delivery-audit.json
```

Replace each receipt path with the captured ZIP for the sample day. The
receipt cutoff defaults to the current UTC time. Save the audit's cutoff and
use it to reproduce the same observations. The audit records the selected
OMIE hashes, source timing warnings, ESIOS archive hashes and the hash of the
rebuilt price ledger. Continuous trade cash and aFRR statements still come
from the site's venue and operator records. Use the applicable invoice
revision when auditing settlement against a bill.

## Verification and site dependencies

The installed wheel was checked with a synthetic forecast-to-schedule and clearing workflow, a consecutive-date charge handoff, and a delivery audit. An archived-operator rehearsal also used OMIE and ESIOS receipts for day-ahead forecast issuance and price reconstruction, with simulated private site records for fills, metering and settlement. The [matched historical performance report](pilot-performance.md) records portfolio net profit, market cash, downside, runtime and gaps to hindsight. The [prospective evaluation](pilot-validation-plan.md) reserves 1 March through 31 May 2027 for the frozen challenger. The benchmark uses transaction and reserve activation replays.

Run the end-to-end fixtures from the same checkout. They exercise an asymmetric battery on the long October delivery day, an ignored late forecast revision, a stale input, cash reconstruction, schedule validation, dashboard rendering, and cash and telemetry checks for all declared market inputs.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_owner*.py" -q
```

Historical portfolio risk and market coverage remain available in the existing replay dashboard and reports. The separate [prospective evaluation](pilot-validation-plan.md) governs policy review. A live site needs supply of point-in-time price forecasts, projected and metered state of charge, asset-specific wear and settlement treatment, and operational integration tests. Confirm rights for both use and redistribution of forecast and market data. See the [commercial validation notes](replay-guide.md#commercial-validation).

Intraday execution requires verified fills. For reserve, confirm capacity award feeds, site eligibility, activation receipt, reserve delivery measurements and settlement with the operator. The delivery audit can ingest those cash and meter records once a site supplies them. Validate order handling and cancellation in the owner's approved environment before any market access or dispatch is connected.
