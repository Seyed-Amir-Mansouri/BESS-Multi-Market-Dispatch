# Review continuous intraday orders

The continuous shadow planner starts from the owner's saved two-day plan and confirmed energy and reserve positions. Each preview uses a timestamped displayed book and the open quantities of working orders. It keeps the day-ahead plan's closing charge. Run it again when positions, quotes, reserve, or the projected battery charge change.

Use [continuous position reconciliation](continuous-position-reconciliation.md)
to carry confirmed fills and remaining order exposure into a new snapshot.

## Prepare one snapshot

- **Plan and asset** use the saved day-ahead schedule and the original asset configuration. The continuous fee, displayed depth share and slippage allowance use `continuous_assumptions`. The defaults use 1% of displayed depth and a EUR 2/MWh slippage allowance.
- **Confirmed positions** use the [intraday snapshot fields](owner-intraday.md#prepare-the-gate-inputs) plus `pending_buy_mw,pending_sell_mw`. Include every remaining delivery quarter strictly after the decision time, including contracts that have closed. The pending fields are the positive outstanding quantities which can still affect the position. Enter explicit zeroes for complete reconciliations with no pending quantity. Position receipts must follow the latest venue reopening and, when applicable, the scheduled capacity award publication.
- **Opening charge** uses the same JSON fields as the intraday planner. Supply projected usable charge at the first remaining delivery quarter based on telemetry and the commitments up to that quarter.
- **Book** uses the JSON snapshot below. Use the venue's current session state and reopening time. Each quote has a delivery timestamp, best bid and ask prices in EUR/MWh, and displayed bid and ask depth in MW. Use zero MW for an unavailable side. Archived auction decisions, awards and trade receipts remain with the operator's records.

```text
delivery_date                  Spanish delivery date, YYYY-MM-DD
trading_state                  open
received_utc                   Book snapshot receipt with a UTC offset
reopened_utc                   Last confirmed venue opening with a UTC offset
recovery_premiums_eur_mwh       Adverse deficit and surplus premiums, in that order
quotes                         Array of rows with delivery_utc, bid_eur_mwh, ask_eur_mwh, bid_mw, ask_mw
```

The planner sizes to the configured share of displayed liquidity. It checks power, state of charge, recovery, and awarded reserve under every combination of independently filled new and working quantities. A new order cannot cross an opposite working order in the same product. Closed contracts remain in the physical schedule. They have zero capacity for new orders.

## Generate and review

```powershell
.\.venv\Scripts\python.exe -m bess_optimizer.pilot plan-continuous `
  --plan runs/owner_pilot/2026-10-25.json --asset-config data/asset.json `
  --book data/continuous-book.json --positions data/continuous-positions.csv `
  --opening data/continuous-opening.json --as-of 2026-10-25T14:00:00Z `
  --output runs/owner_pilot/2026-10-25-continuous.json

.\.venv\Scripts\python.exe -m bess_optimizer.pilot dashboard `
  --plan runs/owner_pilot/2026-10-25.json --continuous runs/owner_pilot/2026-10-25-continuous.json
```

Use the historical `--as-of` switch for rehearsals. In operation the command uses the current time. A preview expires at the earliest applicable quote or position age limit, an offered product's close, the next auction or reserve publication boundary, or the next physical quarter. The book age defaults to **30 seconds**. The position and opening charge age defaults to **120 seconds**. Use `status --plan` with the preview path to check expiry before review.

The dashboard reports incremental cash if each new order fills at its price limit and working quantities stay unchanged. It separately shows the weakest outcome among the modeled combinations of buy-only, sell-only, both and zero fills for new and, when present, working quantities. Each case uses the same opening position and closing target as its matched control. Cash includes configured costs and the adverse recovery price proxy. Confirm live venue access, fills and battery measurements as part of the site pilot and use the [delivery audit](owner-pilot.md#audit-a-completed-delivery-day) for the actual settlement evidence.
