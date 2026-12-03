# Two-day planning and validation

The default strategy plans two consecutive delivery days and commits only Day 1. Its closing charge becomes the next delivery day's opening charge. Day 2 uses a separate point-price forecast with publication checks at Day 1's auction gate. Tomorrow's realized prices enter only the hindsight reference. The horizon follows delivery days, including the longer and shorter days at daylight-saving changes.

Day-ahead commitments fix the overnight charge target. IDA1, IDA2, IDA3, continuous trading and aFRR respect that target, including charge recovery after activation. The final evaluated day returns to the configured terminal charge, so profit does not include free depletion of the battery. IDA1 remains enabled by default.

## Full-year results

The evaluation covers November 1, 2025 through October 31, 2026: 365 delivery days and 35,040 quarter-hours. Day-ahead and intraday forecast models use training through September 30, 2025 and calibration through October 31, 2025. The aFRR model uses training through April 30, 2026 and calibration through June 30, 2026, before its first eligible capacity auction.

The reference asset has 20 MW import and export limits, 40 MWh usable capacity, 95% charge and discharge efficiency, and 20 MWh starting and final charge. Wear costs EUR 5 per discharged MWh. The configured final scheduled-import fee is EUR 0.0407/MWh; auction and continuous assumptions are recorded with the results.

| Markets | One-day net profit | Two-day net profit | Shared perfect foresight | One-day capture | Two-day capture |
|---|---:|---:|---:|---:|---:|
| Day-ahead | EUR 1,494,658.43 | EUR 1,514,951.67 | EUR 1,765,364.55 | 84.7% | 85.8% |
| Day-ahead + IDA1-3 | EUR 1,500,903.23 | EUR 1,517,936.57 | EUR 2,452,724.45-2,594,387.27 | 57.9-61.2% | 58.5-61.9% |
| Day-ahead + IDA1-3 + continuous + aFRR | EUR 1,520,273.25 | EUR 1,529,700.32 | EUR 2,724,877.31-2,998,559.96 | 50.7-55.8% | 51.0-56.1% |

Both policies use the same first-day forecasts, market availability, costs and shared foresight denominator. The one-day policy resets charge at each daily close; the two-day policy carries charge between days. The gain therefore compares those two complete operating policies.

| Markets | Two-day gain | Gain versus one-day | One-day gap to foresight | Two-day gap to foresight |
|---|---:|---:|---:|---:|
| Day-ahead | EUR 20,293.24 | 1.36% | 15.3% | 14.2% |
| Day-ahead + IDA1-3 | EUR 17,033.33 | 1.13% | 38.8-42.1% | 38.1-41.5% |
| Day-ahead + IDA1-3 + continuous + aFRR | EUR 9,427.07 | 0.62% | 44.2-49.3% | 43.9-49.0% |

The shared multi-market foresight floor also uses verified saved daily-reset hindsight schedules where they improve the feasible profit. Those schedules remain feasible when intermediate overnight inventory is free. The upper bound comes from the current full-period linked model.

The earlier day-ahead capture of 89.5% used a daily-reset hindsight reference. This comparison uses the same unrestricted overnight reference for both policies, which gives 84.7% for one-day and 85.8% for two-day.

Full precision is saved in [the comparison CSV](two-day-results.csv). Local replay outputs are in `runs/two_day_day_ahead` and `runs/two_day_results`.

## How the reference is checked

Day-ahead perfect foresight optimizes the full evaluation window with the same physical starting and final charge. Multi-market hindsight can choose its own intermediate overnight inventory. Linked feasible schedules provide a profit floor. Relaxed blocks with canceling inventory prices provide a full-period upper bound. Reported capture ranges cover the remaining solver gap and both tested aFRR activation orders. A time-limited incumbent is not treated as the exact optimum.

Upward-first and downward-first activation are alternative delivery cases. Their cash is not added together.

Both sides use the same market archives and daily availability. Every annual delivery date remains in the evaluation. The archive supports continuous trading on 184 dates and verified aFRR participation on 41 dates; other dates retain the energy markets supported by their records. These figures describe market eligibility, not a requirement to submit a bid or win a reserve award.

The aFRR replay uses public system activation fractions, with provider closing records replacing incomplete system observations on July 20 and 28, 2026.

Physical charge, interval completeness, overnight handoffs, aFRR delivery and cash are independently reconstructed. Input fingerprints, frozen forecast settings, daily results and solver bounds are saved with the run. Profit capture is strategy net profit divided by hindsight net profit; the percentage gap is 100 minus capture. Individual market cash contributions are allocations from a joint trading schedule, rather than separate standalone market optima.

## Reproduce

The commands reuse the audited local annual archives and the existing public aFRR forecast and activation inputs. They require the `analysis`, `afrr` and `gurobi` dependencies and a usable Gurobi license.

```powershell
.\.venv\Scripts\python.exe -m experiments.two_day_results prepare
.\.venv\Scripts\python.exe -m experiments.two_day_results day-ahead
.\.venv\Scripts\python.exe -m experiments.two_day_results forecasts

$periods = @(
    @('nov_dec', '2025-11-01', '2025-12-31'),
    @('jan_feb', '2026-01-01', '2026-02-28'),
    @('mar_apr', '2026-03-01', '2026-04-30'),
    @('may_jun', '2026-05-01', '2026-06-30'),
    @('jul_aug', '2026-07-01', '2026-08-31'),
    @('sep_oct', '2026-09-01', '2026-10-31')
)
foreach ($period in $periods) {
    $name, $start, $end = $period
    $output = "runs/two_day_results/$name"
    .\.venv\Scripts\python.exe -m experiments.two_day_results markets --start $start --end $end --output $output --seconds 6
    if ($LASTEXITCODE) { throw "Market replay failed: $name" }
    .\.venv\Scripts\python.exe -m experiments.two_day_results linked --start $start --end $end --output $output --seconds 8 --block-days 7
    if ($LASTEXITCODE) { throw "Linked reference failed: $name" }
}
.\.venv\Scripts\python.exe -m experiments.two_day_results summarize

foreach ($period in $periods) {
    $name, $start, $end = $period
    .\.venv\Scripts\python.exe -m experiments.lookahead_comparison replay --block $name --start $start --end $end
    if ($LASTEXITCODE) { throw "One-day comparison failed: $name" }
}
.\.venv\Scripts\python.exe -m experiments.lookahead_comparison summarize
```

`prepare` appends November 1, 2026 as a planning-only day. Its cash is excluded from the annual result. Older daily-reset reports remain archived and are excluded from the dashboard's default backtest selection.

If a block stops, add `--resume` to its `markets` command to retain complete, verified daily checkpoints. A resumed block keeps its full daily cash and charge record; optional interval diagnostics for the continued dates are saved separately in `dispatch_continued.csv`. Market opportunities are cached against the recorded input and model fingerprints for reuse by the matched hindsight cases.

Linked hindsight saves each validated week under `reference_checkpoints`, with its input, model, date and solver settings in the checkpoint key. Repeat the same command after an interruption to resume those completed solves. The one-day comparison reuses the audited saved one-day baseline and combined replay, verifies their assumptions and archives, and reconstructs the auction-only dates under the matched recovery settings. Its shared reference uses the strongest verified feasible profit while retaining the current unrestricted full-period upper bound.

Validation: all 413 tests passed in the source checkout without market data or prior results. The dashboard opened on the two-day annual baseline with the matched comparison table and no exceptions. Modeled aFRR calls passed the independent delivery and cash checks.
