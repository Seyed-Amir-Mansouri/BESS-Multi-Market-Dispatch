# Review aFRR capacity offers

The owner pilot sizes whole-MW upward and downward capacity offers from a captured capacity forecast and the battery's confirmed energy position. It keeps the original two-day plan's delivery date and closing charge. Run it after IDA1 position confirmation and before the capacity gate.

## Prepare the evidence

- **Forecast archive and model lock** use the single-day ZIP from the [pre-gate capacity forecast workflow](capacity-gate-evidence.md) and its model lock. The preview checks the date, receipt time, content hashes and model fingerprint.
- **Plan and asset** use the saved day-ahead plan and the original asset configuration. Supply the opening charge projection in the [owner intraday format](owner-intraday.md#prepare-the-gate-inputs), for the first quarter of the delivery day.
- **Positions and working orders** use the [continuous snapshot fields](owner-continuous.md#prepare-one-snapshot) for the full delivery day. Include all confirmed buys and sales and the pending quantities that can still fill. The reserve and repeat fields in this position CSV are zero before the new award.
- **Qualification** provides the approved upward and downward limits, full-call duration and recovery settings. Use a JSON object with `asset_sha256,valid_from,valid_through,received_utc,max_up_mw,max_down_mw,full_call_quarters,recovery_quarters,terminal_margin_mwh`. The SHA-256 is that of the original asset JSON. The owner supplies the qualification dates, configured call window and closing margin from site evidence.
- **Activation history** uses `delivery_utc,received_utc,afrr_activation_up_mwh,afrr_activation_down_mwh,afrr_reserve_up_mw,afrr_reserve_down_mw`. Each receipt follows delivery. The planner uses the latest eligible revision per quarter, the registered three-day publication gap, and the 28-day lookback. The repeated-call guard needs at least seven historical observations per wall-clock quarter.

The [public aFRR collector](afrr-market-receipts.md) exports this activation history from verified ESIOS receipts.

```powershell
.\.venv\Scripts\python.exe -m bess_optimizer.pilot plan-capacity `
  --plan runs/owner_pilot/2027-03-01.json --asset-config data/asset.json `
  --forecast-archive runs/capacity_gate_evidence/receipts/2027-03-01.zip `
  --model-lock docs/capacity-gate-evidence-lock.json --positions data/capacity-positions.csv `
  --opening data/capacity-opening.json --qualification data/capacity-qualification.json `
  --activation-history data/capacity-activation-vintages.csv `
  --output runs/owner_pilot/2027-03-01-capacity.json

.\.venv\Scripts\python.exe -m bess_optimizer.pilot dashboard `
  --plan runs/owner_pilot/2027-03-01.json --capacity runs/owner_pilot/2027-03-01-capacity.json
```

In operation the command uses the current time. Use `--as-of` for historical rehearsals. The preview inherits the normal capacity gate and expires earlier if the forecast, confirmed position or opening projection becomes stale. The default freshness and solve budgets are **30 minutes** and **30 seconds**. Check the preview with `status --plan`. A timeout result can be reviewed if it passes the independent capacity checks.

The preview protects fixed power modes, full calls, repeated activation, and the planned reserve-free recovery window under adverse working-order fills. Upward capacity uses the position after all pending sales. Downward capacity uses the position after all pending purchases. The preview reserves the qualified final recovery quarters and checks whether the closing charge can be reached from the later of that window's start and the last continuous gate.

The forecast values are modeled gross capacity receipts using the registered price-taking estimate above the median. Offers require a nonnegative median, and prices displayed in the ledger are rounded down to cents. Use verified operator awards for subsequent energy and reserve positions. The [delivery audit](owner-pilot.md#audit-a-completed-delivery-day) reconciles supplied capacity and balancing-energy statements after delivery.

Use the [balancing-energy workflow](owner-balancing.md) to review backup and rolling quotes for confirmed awards.
