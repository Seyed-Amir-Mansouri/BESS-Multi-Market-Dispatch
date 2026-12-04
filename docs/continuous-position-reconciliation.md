# Reconcile continuous fills and working orders

Use the position reconciler between continuous intraday reviews. It applies
newly confirmed fills to the battery's energy position and carries forward
all unfilled quantities still exposed to execution. A cancellation request
leaves the remaining quantity reserved until the venue confirms it.

## Anchor the first position snapshot

Provide the confirmed positions CSV for all remaining quarters. Use the
[continuous planner's position fields](owner-continuous.md#prepare-one-snapshot)
plus `position_scope,position_revision,venue_sequence,position_as_of_utc`.
Use the same receipt time, scope, revision and venue sequence on every row.
The positions already include fills observed through that sequence. Their
working MW must match the complete order state at that sequence.
`position_as_of_utc` identifies the decision time used to select the
remaining delivery quarters. It can follow the venue receipt time.

`position_scope` identifies the same battery and venue account in both
order states. `position_revision` identifies the current non-continuous
position baseline. Start a new baseline after an auction clearing, reserve
or other position change, a venue reopening, or a delivery day change.

Keep complete venue order snapshots in this normalized JSON format. Include
previously observed orders after they become terminal, so a missing order
cannot release its inventory or reapply its earlier fills.

```json
{
  "schema_version": 1,
  "kind": "continuous_order_state",
  "delivery_date": "2026-10-25",
  "position_scope": "battery-a",
  "position_revision": "post-ida3-4",
  "venue_sequence": 101,
  "received_utc": "2026-10-25T13:59:55Z",
  "reopened_utc": "2026-10-25T09:21:00Z",
  "orders": [
    {
      "order_id": "order-a",
      "delivery_utc": "2026-10-25T15:15:00Z",
      "side": "sell",
      "filled_mw": 0.4,
      "remaining_mw": 0.2,
      "status": "cancel_pending"
    }
  ]
}
```

`filled_mw` is cumulative executed MW for that venue order. Convert trade
records into this quantity before normalization. The reconciler applies
only the increase and converts it to the quarter's scheduled MWh. Buys
decrease net scheduled exports and sales increase them.

Use `submission_pending`, `working` and `cancel_pending` for orders whose
remaining quantity can still fill. Use `filled`, `cancelled`, `expired`
or `rejected` with zero remaining MW for confirmed terminal orders.
The normalized order ID retains the original side and delivery product.
If the venue corrects a cumulative fill downward, start again with a
confirmed position baseline that includes the correction.

## Advance the position

```powershell
.\.venv\Scripts\python.exe -m bess_optimizer.pilot reconcile-continuous `
  --positions runs/owner_pilot/positions-100.csv `
  --previous-orders runs/owner_pilot/orders-100.json `
  --current-orders runs/owner_pilot/orders-101.json `
  --output runs/owner_pilot/reconciled-101
```

Pass the output `positions.csv` to `plan-continuous --positions`. For the
next reconciliation, use that CSV and the output `order-state.json` as the
previous inputs. Provide a fresh projected opening charge and book to the
planner. In operation the command selects the remaining quarters at the
current time. Use the same historical `--as-of` for reconciliation and the
planner when reproducing a decision. The default position freshness limit is
120 seconds.

`evidence.json` records hashes, fill deltas, the previous and current
venue sequence, and unresolved orders for quarters outside the remaining
schedule. Reconcile any earlier unsettled trades in the delivery audit and
account for their effect on the measured opening charge. The command operates
on the local evidence and prepares a position snapshot for shadow review.
