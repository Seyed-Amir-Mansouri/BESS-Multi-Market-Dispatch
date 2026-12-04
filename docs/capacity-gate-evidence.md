# Pre-gate aFRR capacity forecasts

The reserved replay consumes capacity price forecasts that existed before each aFRR gate. The operational capture command uses the frozen research fit and runs from pre-gate inputs. It records both directions across all delivery quarters. The fit retains the existing training through 30 April 2026 and calibration through 30 June 2026. A rebuild must reproduce the archived forecasts for all 9,504 historical intervals before it can issue a model lock.

## Verify the frozen fit

From the project directory, use the scientific environment and the frozen model artifact under `runs/capacity_gate_evidence`.

```powershell
.\.venv\Scripts\python.exe -m experiments.capacity_gate_evidence verify --model runs/capacity_gate_evidence/frozen-model.json
```

Keep the [model evidence lock](capacity-gate-evidence-lock.json) with the model, the [prospective replay protocol](forward-prospective-protocol.json), and the signed research archives. The initial `freeze --model <path>` rebuilt the fit from the signed archives before the first reserved DA gate. With the lock in place, the same command verifies the saved model. Preserve the artifact bytes and the recorded library versions as part of the private pilot release.

## Capture one delivery day

Run after the relevant auction reports are received and before the capacity cutoff in the registered Spanish market calendar. The operator adapter reads the verified [OMIE](omie-operator-receipts.md), [fundamental](fundamental-capture.md) and [aFRR](afrr-market-receipts.md) receipt archives directly.

```powershell
.\.venv\Scripts\python.exe -m experiments.pilot_capacity_forecast issue `
  --model runs/capacity_gate_evidence/frozen-model.json --date 2027-03-01 `
  --omie-receipts runs/omie_receipts --fundamental-receipts runs/fundamental_capture/receipts `
  --afrr-receipts runs/afrr_market_receipts --archive runs/capacity_gate_evidence/receipts
```

The adapter selects a complete current-day DA clearing and any available
IDA1 result. It uses up to 14 prior days of DA receipts, the current day's
fundamental forecasts and capacity prices from the 3- and 7-day lags.
Receipt times must precede the input cutoff. The normalized input
fingerprints and raw receipt references are included in the standard ZIP.
Run the same command with `verify` in place of `issue` to reproduce the
archived quotes and input snapshots from those original receipts.

### Capture from normalized source files

The registered command also accepts normalized publisher files supplied by
the operator. Preserve the upstream files and their original receipt times.

- **Auctions** use the normalized OMIE format, including `market`, `delivery_utc`, `duration_minutes`, `status`, `price_eur_mwh` and `volume_report_issued_at`. Supply a complete published DA clearing for the delivery day. Supply available IDA1 results and up to 14 days of earlier DA reports for the registered lags. The capture uses only reports available strictly before its snapshot.
- **Fundamentals** use the exact `fundamental_vintages.csv` format in the [replay runbook](forward-prospective-replay.md). Each delivery hour needs a pre-snapshot demand, wind, and solar value.
- **Reserve price history** uses `delivery_utc,received_utc,afrr_reserve_up_price,afrr_reserve_down_price`. Include original receipt times for the previously published prices. The capture selects the last eligible revision for the registered 3- and 7-day lags. Missing lag or IDA1 features appear in the coverage counts. The model accepts those missing features, and reserve participation remains subject to position confirmation and replay checks.

The [ESIOS receipt collector](fundamental-capture.md) builds the fundamentals file from fresh, timestamped responses.
The [public aFRR collector](afrr-market-receipts.md) supplies the reserve
price history with observed receipts.

```powershell
.\.venv\Scripts\python.exe -m experiments.capacity_gate_evidence capture `
  --model runs/capacity_gate_evidence/frozen-model.json --date 2027-03-01 `
  --auctions runs/gate_inputs/omie.csv --fundamentals runs/gate_inputs/fundamental_vintages.csv `
  --market runs/gate_inputs/reserve_price_vintages.csv --archive runs/capacity_gate_evidence/receipts
```

Use the operator's synchronized clock. Both paths record the actual inference
and receipt times, input fingerprints, feature coverage, quotes and exact
source snapshots. The archive keeps one forecast per delivery date and
requires publication before the capacity gate. Each captured day also needs
independently checked awards, curves and activation evidence before the
reserved cash replay can include aFRR.

## Export to the reserved replay

```powershell
.\.venv\Scripts\python.exe -m experiments.capacity_gate_evidence export `
  --model runs/capacity_gate_evidence/frozen-model.json --archive runs/capacity_gate_evidence/receipts `
  --output runs/forward_evidence/reserve/forecast
```

Export recomputes every archived estimate from its preserved inputs and model, checks the pre-gate times and publishes `intervals.csv`, `screen.json` and a fingerprint manifest. The command creates the target directory on the first export and accepts an identical export on retry. Use a new destination for changed coverage and preserve earlier exports with their evidence. The [package builder](pilot-replay-inputs.md) verifies the export and records unavailable reserve dates in the market coverage ledger after the reserved window closes.
