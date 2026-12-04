# Review aFRR balancing-energy quotes

The owner pilot reviews mandatory balancing-energy quotes from confirmed capacity awards. The backup preview covers the awarded delivery day. A rolling preview reprices one awarded quarter using the latest confirmed energy position, unresolved working orders and projected usable charge.

## Prepare the evidence

- **Plan, asset and capacity** use the original day-ahead plan, its asset configuration and the verified capacity preview for the same delivery day.
- **Awards** use `delivery_utc,received_utc,awarded_up_mw,awarded_down_mw` for the whole delivery day. Record confirmed operator awards and include zero rows. The command checks whole MW against the earlier reviewed capacity.
- **Positions and opening charge** use the [continuous snapshot format](owner-continuous.md#prepare-one-snapshot). For backup use the entire day starting at midnight. For rolling use every future delivery quarter and project charge at the first one using the latest telemetry and any active delivery. The reserve columns must match the confirmed awards. The preview uses the repeated-call profile from the capacity review.
- **Recovery prices** use `delivery_utc,received_utc,recovery_sell_eur_mwh,recovery_buy_eur_mwh` for every quarter of the capacity preview's recovery window. Use the latest timestamped forecast available before the decision.
- **Price limits** use a JSON object with `min_eur_mwh` and `max_eur_mwh`. Supply the operator's approved cent-aligned market limits.

```powershell
.\.venv\Scripts\python.exe -m bess_optimizer.pilot plan-balancing `
  --mode backup --plan runs/owner_pilot/2027-03-01.json --asset-config data/asset.json `
  --capacity runs/owner_pilot/2027-03-01-capacity.json --awards data/awards.csv `
  --positions data/backup-positions.csv --opening data/backup-opening.json `
  --recovery data/recovery-prices.csv --limits data/energy-price-limits.json `
  --output runs/owner_pilot/2027-03-01-energy-backup.json

.\.venv\Scripts\python.exe -m bess_optimizer.pilot dashboard `
  --plan runs/owner_pilot/2027-03-01.json --capacity runs/owner_pilot/2027-03-01-capacity.json `
  --balancing runs/owner_pilot/2027-03-01-energy-backup.json
```

For rolling review, use `--mode rolling --delivery-utc <offset-aware delivery quarter>` and the refreshed positions, charge projection and prices. Use a separate output per decision to preserve the backup and quote history. The command uses the recorded Spanish market calendar for the backup deadline and the rolling product's energy gate. Each rolling preview also expires at the next delivery boundary or intervening intraday auction gate if either comes first. The default freshness limits are **30 minutes** for backup and **5 minutes** for rolling. Use `--as-of` for historical replays and `status --plan` to check a saved preview.

Quotes reflect metered operating costs and the forecast value of restoring stored energy. The preview checks the entire remaining award against fixed-mode power, usable charge, full and repeated calls, recovery, and pending working fills before pricing. The JSON keeps mandatory awarded MW separate from reviewed quote quantities. It flags quotes that hit the configured limits and leave a break-even shortfall. A physical exception preserves the mandatory MW and withholds reviewed quote quantities. Either exception returns exit code 2 with the evidence intact. Reconcile delivered cash and metered dispatch afterward with the [delivery audit](owner-pilot.md#audit-a-completed-delivery-day).
