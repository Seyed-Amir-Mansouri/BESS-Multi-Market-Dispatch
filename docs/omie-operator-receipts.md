# Capture OMIE auction results with receipt times

The owner workflow can collect the original Spanish OMIE price reports,
volume reports and available intraday cancellation notices. The collector
supports DA and IDA1–3. Each verified capture stores the source filenames,
versions, checksums and actual observed receipt times in a checksum-addressed
ZIP. [OMIE public-file formats](https://www.omie.es/sites/default/files/2025-09/formato_ficheros_inf_pub_137.pdf)

## Capture one completed auction

Use the delivery date and the market's Spanish auction calendar. Fetch the
results after the auction closes. If prices, Spanish clearing volumes or
cancellation evidence are still incomplete, rerun the capture once OMIE has
published the missing files.

```powershell
.\.venv\Scripts\python.exe -m bess_optimizer.pilot.omie_capture capture `
  --date 2027-02-28 --market DA --archive runs/omie_receipts
```

By default the command requests version 1 for each file. Use
`--price-version`, `--volume-version`, or `--cancellation-version` for a
specific OMIE revision. The collector checks the actual delivery calendar and
the number of cleared and cancelled products. Use a synchronized operator
clock. An archive downloaded later certifies when the operator received it,
so keep point-in-time captures throughout the pilot.

An embedded source issue time can precede the auction close. For example, OMIE
served an IDA3 volume file for 30 November 2026 with a 09:45 Madrid header
against the published 10:00 close. The receipt keeps both clocks and flags
the discrepancy. Use observed receipt times to establish availability.
[Published IDA gate times](https://www.nemo-committee.eu/ida)

## Export verified vintages for planning

```powershell
.\.venv\Scripts\python.exe -m bess_optimizer.pilot.omie_capture export `
  --start 2027-02-15 --end 2027-02-28 --markets DA --archive runs/omie_receipts `
  --output runs/gate_inputs/omie-da-through-2027-02-28
```

The export verifies each archive before publishing `auction-vintages.csv`
and `evidence.json` together. The evidence records checksums, missing dates
and markets, and issue-time warnings. The CSV preserves source issue time,
observed receipt time and revision identity. For a cancelled product, the
issue-time column carries the cancellation notice's timestamp. A repeated
download of the same normalized result keeps its first verified receipt.

Pass the DA CSV to the [price forecast adapter](owner-da-price-forecasts.md)
as `--recent-auctions`. The adapter uses only complete reports received
strictly before the forecast snapshot. Multiple revisions can share one
provider issue minute, and the adapter uses the original observed time to
order the complete revisions within that minute.
