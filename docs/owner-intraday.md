# Review intraday auction orders

The owner pilot can produce a shadow order preview for IDA1, IDA2 or IDA3 after the preceding positions are confirmed. It uses the two-day plan's delivery date, asset configuration and closing charge. Run it from a fresh snapshot whenever confirmed positions or battery availability change.

## Prepare the gate inputs

- **Plan and asset** use the saved first-day schedule from the two-day planner and the original asset JSON. Auction fee, quote buffer and volume share come from that asset configuration when specified.
- **Confirmed positions** use a CSV with `delivery_utc,received_utc,committed_mwh,da_clearing_eur_mwh,reserve_up_mw,reserve_down_mw,repeat_up_fraction,repeat_down_fraction`. Use one row per eligible quarter and include all confirmed energy commitments for the battery, including any earlier continuous fills. Positive committed MWh is net export. Supply the timestamp of the reconciled position and reserve record. IDA2 and IDA3 require the snapshot after the prior auction gate and the scheduled reserve award publication. Enter explicit zero awards and repeat fractions for unencumbered intervals.
- **Opening charge** uses a JSON object with `delivery_utc`, `received_utc` and `soc_mwh`. Supply the projected usable charge at the first eligible delivery quarter from telemetry and the commitments leading up to it. For IDA3 that quarter starts at local noon.
- **Forecast** uses one timestamped JSON snapshot for the selected auction. Keep the provider or model evidence supporting the price and liquidity scenarios.

The [IDA forecast adapter](owner-ida-price-forecasts.md) builds this JSON
from the registered fixed fit and point-in-time market receipts.

```text
delivery_date                  Spanish delivery date, YYYY-MM-DD
market                         IDA1, IDA2 or IDA3
received_utc                   Forecast snapshot receipt with a UTC offset
delivery_utc                   Sorted eligible quarter-hour start times
quantiles_eur_mwh              One row per quarter, ordered q01 q05 q10 q25 q50 q75 q90 q95 q99
price_scenarios_eur_mwh        One row per joint scenario, one price per eligible quarter
opposing_market_sell_mw        Available selling volume by quarter for buy orders
opposing_market_buy_mw         Available buying volume by quarter for sell orders
recovery_premiums_eur_mwh      Adverse deficit and surplus premiums, in that order
```

Use the Spanish delivery calendar and offset-aware timestamps, including clock changes. The repeat fractions describe the site's accepted same-direction activation stress profile. Select the applicable reserve burst duration with `--reserve-duration-quarters`. The default is one quarter, matching the registered replay's full-call duration. Confirm both inputs with the operator for any awarded reserve.

## Generate and review

```powershell
.\.venv\Scripts\python.exe -m bess_optimizer.pilot plan-intraday `
  --market IDA2 --plan runs/owner_pilot/2026-10-25.json `
  --asset-config data/asset.json --forecast data/ida2-forecast.json `
  --positions data/ida2-positions.csv --opening data/ida2-opening.json `
  --as-of 2026-10-24T19:45:00Z `
  --output runs/owner_pilot/2026-10-25-ida2.json

.\.venv\Scripts\python.exe -m bess_optimizer.pilot dashboard `
  --plan runs/owner_pilot/2026-10-25.json --intraday runs/owner_pilot/2026-10-25-ida2.json
```

The planner rejects stale or incomplete evidence, mismatched asset settings and snapshots at or beyond the gate. Use `--as-of` with an earlier timestamp for a historical rehearsal. The same `status --plan` command used for DA reports input age, gate close and order count for an intraday file. Historical previews are marked for review.

The order file records exact input hashes and independently checks the rounded **0.1 MW** lots against configured liquidity, battery power, usable charge, closing charge tolerance and awarded reserve. The charge envelope covers any subset of rejected, partially filled or fully filled orders. The modeled recovery starts after continuous trading closes for the final quarter or the last active reserve quarter, whichever is later. Review the permitted closing tolerance with the operator. The default **2 MWh** follows the registered research recovery allowance. The risk weight defaults to **0.10**.

The dashboard shows the confirmed schedule, fill-dependent charge range, orders and price limits. Mean and worst-decile cash use supplied price scenarios, the replay's fill assumptions, asset charges and an adverse recovery price proxy. The cash is incremental to the same confirmed position, with reserve activation delivery and revenue subject to the separate operator evidence and replay. Use the existing [delivery audit](owner-pilot.md#audit-a-completed-delivery-day) after the actual fills and meter records arrive.
