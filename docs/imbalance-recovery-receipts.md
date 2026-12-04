# Capture observed imbalance prices for recovery pricing

The collector archives the mainland ESIOS measured imbalance prices used
by the registered recovery estimate. The two series are 763 for upward
imbalances and 764 for downward imbalances. It preserves the original
response bodies and the operator's timestamp for each direction.
[ESIOS measured imbalance prices](https://www.esios.ree.es/es/mercados-y-precios#precio-de-los-desvios-en-tiempo-real)

## Capture after delivery

Set `ESIOS_API_KEY` in the operator process and keep the clock synchronized.
Capture a Spanish delivery day after it ends. An `--end` date extends the
requested range. Repeat captures to preserve later versions. The collector
records when the operator received a value. A backfill therefore establishes
availability at the time of download.

```powershell
.\.venv\Scripts\python.exe -m bess_optimizer.pilot.imbalance_capture capture `
  --start 2027-02-25 --archive runs/imbalance_receipts
```

Exit code 2 reports missing quarters or a missing direction. Valid responses
remain in the archive and can be paired with the other direction after it
arrives. Exit code 1 indicates an input, credential or evidence error.

## Use or export the observed vintages

Pass the raw receipt directory to the
[IDA forecast adapter](owner-ida-price-forecasts.md) using
`--imbalance-archive`. It verifies the archive and uses only receipts before
the decision snapshot. The registered recovery rule also retains its
three-day delivery buffer.

```powershell
.\.venv\Scripts\python.exe -m bess_optimizer.pilot.imbalance_capture export `
  --start 2027-02-04 --end 2027-02-25 --archive runs/imbalance_receipts `
  --output runs/gate_inputs/imbalance-through-2027-02-25
```

The export publishes `imbalance-vintages.csv` and `evidence.json` together.
A paired vintage begins when both directions have been observed for the
same UTC quarter. A change to either direction produces a later vintage
with its own observation time. Negative and zero prices remain unchanged.
The evidence records source hashes and missing quarters by Spanish delivery
date, including the 92- and 100-quarter clock-change days. A partial export
returns exit code 2 and preserves its complete pairs.

Use the exported CSV with `--imbalance` when the planner runs separately
from the raw archive. For owner invoices and metered deviations, use the
actual applicable statement and settlement revision.
The [owner delivery audit](owner-pilot.md#rebuild-public-prices-from-operator-receipts)
can use the original archive to price metered deviations in a shadow review.
