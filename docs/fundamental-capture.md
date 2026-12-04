# Capture point-in-time ESIOS forecasts

The reserved replay needs the demand, wind, and solar forecasts available at each decision. The owner package captures the same three mainland ESIOS indicators used by the registered fit. It records when each fresh response was received and preserves its original contents in a checksum-addressed archive. [REE indicator API documentation](https://api.esios.ree.es/doc/indicator/getting_a_specific_indicator_filtering_values_by_a_date_range_and_geo_ids.html)

## Capture and check a delivery date

Set `ESIOS_API_KEY` in the operator process and keep its clock synchronized. Capture when the provider has published the forecast and before the intended gate. Repeat as needed to pick up source revisions before later decisions.

```powershell
.\.venv\Scripts\python.exe -m bess_optimizer.pilot.fundamental_capture capture `
  --date 2027-03-01 --archive runs/fundamental_capture/receipts

.\.venv\Scripts\python.exe -m bess_optimizer.pilot.fundamental_capture status `
  --start 2027-03-01 --end 2027-03-01 --archive runs/fundamental_capture/receipts
```

Capture returns exit code 2 for incomplete data. Any usable responses from that attempt remain archived. Once the final IDA3 gate has closed, the capture command rejects further requests for that delivery date. The status command checks DA, IDA1–3, and aFRR capacity separately. Each check selects the latest receipt strictly before that gate and reports exact missing UTC hours. IDA3 uses its afternoon delivery products. The day-ahead and capacity checks cover the whole local delivery day, including 23- and 25-hour clock-change days.

Status returns exit code 2 if a gate has closed with incomplete coverage. Upcoming incomplete gates appear as awaiting receipts. A capture completed after an earlier gate can still serve a later gate. The archived time is when this collector received each response, which provides a conservative availability record for the replay.

## Monitor a live decision window

Red Eléctrica lists 11:00 Madrid time for its daily D+1 demand and combined
wind-plus-photovoltaic publication. Use a pre-gate watch to measure when all
three individual feeds needed by the model are available to the operator.
[ESIOS forecast publication schedule](https://www.esios.ree.es/es/previsiones-os)

For example, start at 10:45 Madrid time on the day before delivery. This
polls every 60 seconds with a budget ending at the registered noon DA gate.

```powershell
.\.venv\Scripts\python.exe -m bess_optimizer.pilot.fundamental_capture watch `
  --date 2027-03-01 --gate DA --archive runs/fundamental_capture/receipts `
  --poll-seconds 60 --max-wait-seconds 4500 `
  --output runs/fundamental_capture/watches/2027-03-01-DA.json
```

Choose `IDA1`, `IDA2`, `IDA3` or `"aFRR capacity"` for a later gate. The
watch returns as soon as the archived receipts cover the requested products.
It can combine partial results from different polls. It stops starting polls
at the earlier of the gate and the polling deadline. A request still in
progress may finish after that deadline. The receipt time determines the
gates for which that response qualifies.

The report records the check time, missing UTC hours, archive hashes, failed
attempts and how much time remained when the last required forecast was first
received. Exit code 0 means the gate is open and all fundamental forecasts
are available. Exit code 2 records waiting at the polling deadline, missed
coverage at a closed gate, or a closed gate with complete archived evidence.
Exit code 1 indicates an input, credential or evidence error. Use the report
path and exit code together. Keep a separate report for each gate and
invocation when measuring coverage reliability.

Forecast coverage is one input to the owner workflow. The price forecast,
site positions, solver, and required execution reviews still have to complete
before the relevant decision.

## Export the replay and capacity inputs

```powershell
.\.venv\Scripts\python.exe -m bess_optimizer.pilot.fundamental_capture export `
  --start 2027-03-01 --end 2027-05-31 --archive runs/fundamental_capture/receipts `
  --output runs/forward_evidence/fundamental_vintages.csv
```

Export rebuilds the normalized vintages from verified raw archives. It prints the source fingerprints, exported file hash, and gate coverage. The CSV works with the [pre-gate capacity capture](capacity-gate-evidence.md) during the window and with the [locked prospective replay](forward-prospective-replay.md) after the window. An interim export contains the receipts available at that point. Review missed coverage before running the final comparison. Keep the receipt ZIPs and the final export in the private pilot archive.
