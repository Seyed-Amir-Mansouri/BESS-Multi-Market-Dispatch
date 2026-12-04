# Second-day forecast study reproduction

Run the study from the project directory with its existing research archives and Gurobi license. It verifies the signed calibration artifacts, reconstructs the frozen forward curve, and reproduces the day-ahead control on both evaluation windows. Two variants change only the second-day forecast. The separate realized-forward diagnostic is settled only in day-ahead and uses prices unavailable at the decision.

```powershell
.\.venv\Scripts\python.exe -m experiments.forward_horizon_prepare
$blocks = @(
    @('auctions', '2025-11-01', '2026-01-31'),
    @('auctions', '2026-02-01', '2026-04-30'),
    @('auctions', '2026-05-01', '2026-07-31'),
    @('auctions', '2026-08-01', '2026-10-31'),
    @('all_markets', '2026-07-01', '2026-07-16'),
    @('all_markets', '2026-07-17', '2026-08-01'),
    @('all_markets', '2026-08-02', '2026-08-17'),
    @('all_markets', '2026-08-18', '2026-08-31')
)
foreach ($block in $blocks) {
    $scope, $first, $last = $block
    .\.venv\Scripts\python.exe -m experiments.forward_horizon_replay --mode $scope --start $first --end $last
    if ($LASTEXITCODE) { throw "Forward replay failed for $scope $first to $last" }
}
.\.venv\Scripts\python.exe -m experiments.forward_horizon_report
.\.venv\Scripts\python.exe -m experiments.forecast_calibration_comparison --include-coordination --include-forward
```

Use the same disjoint blocks to resume. Each atomic checkpoint stores a complete delivery day's cases. The chart and [performance comparison](pilot-performance.md) use the original quote set within the rebuilt hindsight reference. The horizon variants change forecast inputs while sharing the same window opening and closing charge, asset limits, reserve policy and market execution.

## First-day cash screen

The [cash-screen plan](forward-cash-screen-plan.json) compares the aligned and original forward-price schedules with the same opening charge and the existing forecast cash budget. The replay reuses already verified market settlements only for an identical input schedule. Other schedules pass through the original auction and reserve checks.

```powershell
.\.venv\Scripts\python.exe -m experiments.forward_cash_screen_prepare
$blocks = @(
    @('auctions', '2025-11-01', '2026-02-28'),
    @('auctions', '2026-03-01', '2026-06-30'),
    @('auctions', '2026-07-01', '2026-10-31'),
    @('all_markets', '2026-07-01', '2026-07-20'),
    @('all_markets', '2026-07-21', '2026-08-10'),
    @('all_markets', '2026-08-11', '2026-08-31')
)
foreach ($block in $blocks) {
    $scope, $first, $last = $block
    .\.venv\Scripts\python.exe -m experiments.forward_cash_screen_replay --mode $scope --start $first --end $last
    if ($LASTEXITCODE) { throw "Cash-screen replay failed for $scope $first to $last" }
}
.\.venv\Scripts\python.exe -m experiments.forward_cash_screen_report
.\.venv\Scripts\python.exe -m experiments.forecast_calibration_comparison --include-coordination --include-forward --include-cash-screen
```

## Prospective lock

After the historical report has passed its coverage, profit and downside checks, freeze the selected policy before the first gate of the [reserved delivery window](pilot-validation-plan.md).

```powershell
.\.venv\Scripts\python.exe -m experiments.forward_horizon_selection --include-cash-screen --selection docs/forward-horizon-selection.json
.\.venv\Scripts\python.exe -m experiments.forward_horizon_selection --verify-only --selection docs/forward-horizon-selection.json
```

The selection records the tested rule and control, the historical scores and the named source fingerprints. The gate check uses the Spanish day-ahead calendar. Compare the selected policy using the complete reserved window and point-in-time archived inputs. Preserve forecast receipts, market publication times, cleared quantities, physical charge, fees and each reserve case. The aligned rule needs the frozen first-day curve, the forward curve for that same delivery day, and the forward curve for the second day. All three are available before the first day's gate. Use the same frozen fit and rebuild decisions in chronological order. Market and site access, data licensing and prospective outcomes are dependencies for independent validation. Promotion requires that validation and owner approval.
