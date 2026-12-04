# Separate-market challenger replay

The [study plan](market-scope-plan.json) isolates continuous trading and aFRR capacity plus balancing energy. All cases use the signed cash-screened two-day challenger. They keep its daily day-ahead dispatch and charge handoffs fixed within each comparison window. The settings and prospective evaluation are recorded in the [pilot validation plan](pilot-validation-plan.md).

- **Continuous only.** Compare DA and IDA1–3 with and without continuous intraday on 2 March–1 September 2026. All 184 delivery dates have the public trade tapes required by the modeled fill rule.
- **aFRR only.** Compare DA and IDA1–3 with and without reserve on 18 July–23 October 2026. The portfolio carries charge through 98 calendar days. Reserve is eligible on 41 dates and the underlying auctions run throughout.
- **Same dates.** Compare all four market configurations on 1 July–31 August 2026. Report the 24 overlapping reserve-eligible dates separately. The all-market case reuses the audited published challenger run on the same held charge schedule.

The four-auction case uses the same operational recovery window as its paired configuration. Capacity clearing and balancing energy are modeled from verified public records. Import-first and export-first are alternative activation cases. Where post-market action permissions change, linked hindsight is rebuilt using the matched calendar, market rules, and opening and closing charge. Market-level percentages use a feasible schedule’s cash allocation. Portfolio percentages use the summed feasible floor and priced upper bound.

The continuous-only replay can reuse the audited summer energy-only cash when every delivery timestamp, charge value, day-ahead forecast slice and settlement input matches the signed dispatch. Fresh replays use the same public-market fill model. A preread removes trades outside mainland Spain before calling the existing tape parser. Direct comparisons preserved every timestamp, price, volume and excluded ambiguous print on sampled dates in March, May, July and September.

A feasible auction-only hindsight schedule can take zero continuous orders. The continuous reference uses it as a stronger incumbent where its verified cash exceeds the main solve. The priced continuous upper bound still covers the full set of continuous actions.

## Measured results

Over 184 dates, adding continuous trading changed net cash from EUR 849,955.31 to EUR 849,960.95. Continuous trading contributed EUR -34.41 directly. Changes in settlement and battery cash made the paired portfolio gain EUR 5.64.

Over 98 calendar dates, aFRR increased the matched auction result by EUR 9,969.90, to EUR 679,885.84. The challenger won modeled reserve on 35 of the 41 eligible dates. Both modeled activation orders gave the same realized net cash.

In the common 62-day summer comparison, the auctions and continuous-only cases each earned EUR 364,555.63. The aFRR-only and combined cases each earned EUR 367,116.52, a paired gain of EUR 2,560.89. The gain occurred on dates with verified reserve coverage. The [measured comparison](market-scope-summary.csv) records coverage, matched hindsight bounds, capture, downside and processing time.

## Reproduce

The commands use the original local historical archives, signed cash-screen dispatches, audited all-market portfolio, and an available Gurobi license. Start with a fresh output directory for each distinct run. Use disjoint, aligned two-day segments for parallel solves. Repeat an interrupted command with the original inputs and output directory to resume.

```powershell
$windows = @(
  @('continuous_long', '2026-03-02', '2026-09-01', @('B')),
  @('reserve_long', '2026-07-18', '2026-10-23', @('C')),
  @('summer', '2026-07-01', '2026-08-31', @('A', 'B', 'C'))
)
$root = 'runs/market_scope_study'
foreach ($window in $windows) {
  $period, $first, $last, $cases = $window
  $shard = "$period-01"
  $replay = "$root/replay/$shard"
  .\.venv\Scripts\python.exe -m experiments.market_scope_replay --period $period --start $first --end $last --output $replay
  if ($LASTEXITCODE -ne 0) { throw 'Market replay failed' }
  foreach ($case in $cases) {
    $seconds = @{A=3; B=4; C=6}[$case]
    .\.venv\Scripts\python.exe -m experiments.market_scope_reference --period $period --case $case --start $first --end $last --replay $replay --seconds $seconds --output "$root/reference/$shard-$case"
    if ($LASTEXITCODE -ne 0) { throw 'Hindsight reference failed' }
  }
}
.\.venv\Scripts\python.exe -m experiments.market_scope_auction_floor "$root/reference/continuous_long-01-B"
.\.venv\Scripts\python.exe -m experiments.market_scope_report --root $root
```

The report writes `summary.csv`, `market-cash.csv` and `eligible-dates.csv`. Pass `--html` with the owner report path to update its market comparison and downloadable copy. Time-limited solver bounds and feasible allocations can vary with hardware and contention.
