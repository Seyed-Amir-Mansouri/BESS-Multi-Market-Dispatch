# Capture public aFRR capacity and activation inputs

The collector archives the original ESIOS responses for both directions of
Spanish mainland aFRR. It records public capacity price and assigned MW
separately from activated MWh and energy prices. Each source response keeps
its indicator ID, observed receipt time and checksum.
[Red Eléctrica aFRR guide](https://api.esios.ree.es/documents/2399/download?locale=es)

## Capture the two publications

Set `ESIOS_API_KEY` in the operator process and keep its clock synchronized.
Capture capacity after the registered award publication time. Capture
activation after the Spanish delivery day closes. Use `--end` for an
inclusive delivery-date range. Repeat captures when a provider publishes
revisions. The archive records when the operator first observed each
response, including when a historical file is downloaded later.

```powershell
.\.venv\Scripts\python.exe -m bess_optimizer.pilot.afrr_capture capture `
  --kind capacity --start 2027-02-25 --archive runs/afrr_market_receipts
.\.venv\Scripts\python.exe -m bess_optimizer.pilot.afrr_capture capture `
  --kind activation --start 2027-02-25 --archive runs/afrr_market_receipts
```

The capacity price mapping uses indicator 2130 for upward reserve and 634
for downward reserve. Their full ESIOS names and public offer curves agree
with that direction mapping. Some short labels are inconsistent with the
full names. Keep the underlying indicator responses so the economics can
be checked against the public curves.
[ESIOS offer curves](https://www.esios.ree.es/es/curvas-de-ofertas)

## Export inputs for the pilot

```powershell
.\.venv\Scripts\python.exe -m bess_optimizer.pilot.afrr_capture export `
  --start 2027-02-04 --end 2027-02-25 --archive runs/afrr_market_receipts `
  --output runs/gate_inputs/afrr-through-2027-02-25
```

- `reserve-price-vintages.csv` supplies both observed capacity price
  directions for the [pre-gate capacity model](capacity-gate-evidence.md).
- `activation-vintages.csv` supplies observed assigned MW and activated
  MWh for [repeated-call protection](owner-capacity.md). It retains the
  observed receipt time of each complete observation.
- `system-profile.csv` supplies one latest complete public system snapshot
  per quarter. Active directions need a price and positive assigned
  capacity. Use it with independently verified offer curves, the reserved
  forecast archive and the [locked replay workflow](forward-prospective-replay.md)
  after the evaluation window closes.
- `evidence.json` records hashes and coverage by delivery date. It lists
  quarters excluded from the complete system profile.

Use an optional UTC-offset `--as-of` to reproduce an earlier export.
Receipts at or after that snapshot are excluded. Export can write usable
capacity and activation vintages when system coverage is partial. Exit code
2 reports missing quarters or source series. Exit code 1 indicates an input,
credential or archive error.

These are public system totals. The owner capacity and
[balancing-energy workflow](owner-balancing.md) also require confirmed site
awards, measured or projected charge, and the site's actual energy position.
