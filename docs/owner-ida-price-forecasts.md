# Price and risk inputs for IDA shadow orders

The local adapter issues the forecast JSON consumed by the owner review for
IDA1, IDA2 and IDA3. It uses the registered fixed spread fit for each auction,
calibrated price quantiles and 32 joint price scenarios. It also reproduces
the benchmark's opposing-volume estimate and late-day recovery premiums from
past observations. Volume and recovery estimates remain modeled inputs to
order review.

## Issue a gate forecast

Use the [ESIOS receipt collector](fundamental-capture.md) to maintain the
demand, wind and solar evidence for eligible products. Use the
[OMIE receipt collector](omie-operator-receipts.md) to archive each day's DA
clearing and earlier IDA results as they arrive. Keep up to 31 prior delivery
days of DA and same-market IDA reports for the lag and liquidity inputs.
Supply current-day results through the receipt archive. The adapter anchors
to the confirmed current-day DA curve. An earlier IDA spread contributes
when its completed report arrived before the snapshot.

Once the frozen history is too old for recovery estimates, provide the
[verified ESIOS imbalance archive](imbalance-recovery-receipts.md) or an
equivalent CSV with `delivery_utc,received_utc,imbalance_up,imbalance_down`.
The registered recovery calculation uses the last four quarters from at
least ten days of valid history in its 31-day window. It retains a three-day
delivery-date buffer. Preserve the publisher records supporting the provided
values and receipt times.

```powershell
.\.venv\Scripts\python.exe -m experiments.pilot_ida_prices issue `
  --date 2027-03-01 --market IDA2 `
  --fundamentals runs/fundamental_capture/receipts --auctions runs/omie_receipts `
  --imbalance-archive runs/imbalance_receipts `
  --output runs/owner_pilot/2027-03-01-ida2-forecast
```

Run from the registered scientific environment after the required preceding
gates and before the forecast's own gate. The adapter publishes
`forecast.json` and `evidence.json` together. The evidence records the gate,
snapshot time, actual issuance time, runtime, fit scope, and source
fingerprints. Use a new directory for each vintage.

Pass `forecast.json` as `--forecast` to the [owner IDA order review](owner-intraday.md).
The order review still needs the operator's confirmed energy positions,
reserve awards and projected opening charge. Its snapshot must follow
forecast issuance and precede the gate.

## Check a signed historical decision

```powershell
.\.venv\Scripts\python.exe -m experiments.pilot_ida_prices rehearsal `
  --date 2026-07-18 --market IDA3 --output runs/owner_pilot/rehearsal-ida3-prices
```

The rehearsal verifies the delivery timeline, calibrated prices, scenario
paths, opposing-volume estimates and recovery premiums against the signed
historical stage. It records simulated receipt times for the archived
fundamentals. For IDA3 the forecast and order review use the local
afternoon products.
