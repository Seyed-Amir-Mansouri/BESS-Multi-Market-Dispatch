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

## Export the replay and capacity inputs

```powershell
.\.venv\Scripts\python.exe -m bess_optimizer.pilot.fundamental_capture export `
  --start 2027-03-01 --end 2027-05-31 --archive runs/fundamental_capture/receipts `
  --output runs/forward_input_archive/fundamental_vintages.csv
```

Export rebuilds the normalized vintages from verified raw archives. It prints the source fingerprints, exported file hash, and gate coverage. The CSV works with the [pre-gate capacity capture](capacity-gate-evidence.md) during the window and with the [locked prospective replay](forward-prospective-replay.md) after the window. An interim export contains the receipts available at that point. Review missed coverage before running the final comparison. Keep the receipt ZIPs and the final export in the private pilot archive.
