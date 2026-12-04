# Monitor the shadow evidence for a delivery day

Use the same original day-ahead plan across all market previews. The monitor
runs each planner's saved-output checks and verifies the delivery date, asset
and exact plan bytes. The two aFRR balancing stages also check the exact
earlier capacity preview. Continuous intraday can check its position input
against the latest normalized venue snapshot and reconciled positions.

Run the monitor again as new evidence arrives. Use `--require` for evidence
expected by that point in the shift. Use `--active` for decisions being
reviewed now. Each active stage also requires its artifact. Repeat either
flag as needed. Earlier gates remain visible with their current status, so
past auctions can stay in the report while the operator checks a later
decision. A stage outside the site's operating scope can be left out.

```powershell
.\.venv\Scripts\python.exe -m bess_optimizer.pilot monitor-delivery `
  --plan runs/owner_pilot/2026-10-25.json `
  --ida1 runs/owner_pilot/2026-10-25-ida1.json `
  --ida2 runs/owner_pilot/2026-10-25-ida2.json `
  --ida3 runs/owner_pilot/2026-10-25-ida3.json `
  --capacity runs/owner_pilot/2026-10-25-capacity.json `
  --balancing-backup runs/owner_pilot/2026-10-25-balancing-backup.json `
  --balancing-rolling runs/owner_pilot/2026-10-25-balancing-rolling.json `
  --continuous runs/owner_pilot/2026-10-25-continuous.json `
  --continuous-positions runs/owner_pilot/reconciled-101 `
  --require ida3 --require balancing-backup --require continuous-positions `
  --active continuous --as-of 2026-10-25T14:00:00Z
```

In operation omit `--as-of` to use the current UTC time. Historical reviews
are marked in the report. An older day-ahead file without recorded snapshot
provenance can serve as linked archive evidence. For an active live
day-ahead review, produce the plan using the current clock.

The command emits one JSON report containing stage statuses, artifact
hashes, decision times, known expiry times and alert stage names. Treat the
exit code as the result for all supplied evidence and selected checks.

- **0** means the selected checks passed.
- **1** means evidence was invalid, later than the review, or linked to a
  different input. See `invalid_stages` and the per-stage reason.
- **2** means selected evidence was missing, an active preview was unusable,
  or a supplied artifact recorded a balancing or unresolved-order exception.
  See `alert_stages`. Balancing exceptions stay visible after preview expiry.

Supply the most recent reconciliation directory and require
`continuous-positions` when this workflow manages the venue order state. A
new reconciliation requires a new continuous review against its position
file. The monitor relies on the operator or feed adapter to select the
current artifacts and handles local shadow evidence. Use the
[delivery audit](owner-pilot.md#audit-a-completed-delivery-day) to reconcile
the site's metered and settled results after delivery.

Reproduce the cross-market checks with
`python -m unittest discover -s tests -p test_owner_monitor.py`.
