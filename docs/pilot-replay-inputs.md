# Prospective replay evidence package

The package builder snapshots the input evidence for the frozen 1 March–31 May
2027 replay. It derives optional market coverage from the supplied records
before the optimizer calculates profit. In Spain, the reserved window closes
at 22:00 UTC on 31 May 2027. Both package commands enforce that cutoff before
opening any supplied files.

## Stage the evidence

Keep the original provider reports and timestamped receipt archives in private
storage. Stage their normalized exports in `runs/forward_evidence`, using the
schemas in the [replay runbook](forward-prospective-replay.md#input-archive).

- Place `omie.csv`, `esios.csv`, `mibgas.csv` and `fundamental_vintages.csv` at
  the root. The settlement extensions must follow the frozen archives and
  retain the intervening history. Include results through the final delivery
  day and the following DA grid. The builder checks pre-gate forecast coverage
  for DA and IDA1–3 and verifies the normalized files with the locked loader.
- Place OMIE tapes in `continuous.zip` or `continuous/*.zip`. The builder
  keeps the highest numeric version for each required session and records
  the source ZIP, member and member hash. Conflicting copies of the chosen
  version stop packaging. An eligible delivery date needs parseable tapes
  for the date and the previous session.
- Stage aFRR evidence in `reserve/`. A date needs an on-time capacity
  forecast, a complete activation profile, prior observations for
  repeated-call protection, and public capacity clearing that can be
  reproduced in both directions. The builder checks the forecast export
  against `reserve/forecast/capture-manifest.json` when supplied.

The generated `market_availability.csv` records a reason per unavailable
market and date. Missing optional market evidence reduces the matched scope.
Invalid input formats or missing mandatory DA, IDA or imbalance evidence
need correction before the builder publishes a package. Keep original
publication and receipt evidence available for sign-off, since a normalized
timestamp or file checksum alone cannot establish when a provider value
became available.

## Seal, verify and replay

From the project directory, after the window closes and the settlement
evidence is complete:

```powershell
.\.venv\Scripts\python.exe -m experiments.pilot_replay_inputs --source runs/forward_evidence --output runs/forward_input_archive
.\.venv\Scripts\python.exe -m experiments.pilot_replay_inputs --verify --output runs/forward_input_archive
.\.venv\Scripts\python.exe -m experiments.forward_prospective --extension runs/forward_input_archive --output runs/forward_prospective/2027-03_to_2027-05
```

Save the printed input manifest hash with the sign-off. The package carries
the protocol hash, the selected tape versions, the date counts and a SHA-256
inventory of its files. Verification detects altered, missing or extra
files and checks the ledger against the recorded date counts. Use a fresh
package and replay directory when correcting the evidence. Keep the approved
package and original receipt archives available for independent replay.
