# How much did IDA1 and continuous intraday add?

**Neither addition earned a place in the strategy.** The refined portfolio lost €13,516.91 when IDA1 was enabled under public confirmation assumptions. The continuous print sensitivity gained €3.68 in 25 delivery days. Private execution evidence was absent. The [core policy](multistage-core.md) had already failed its downside test. This diagnostic cannot reverse that decision.

All rows use a mainland Spain 20 MW / 40 MWh battery, two-day plans, identical daily charge endpoints and the [registered permissions](multistage-event-design.md). The common core includes day-ahead, IDA2 and IDA3, aFRR capacity and mandatory activation energy, scheduled mFRR, battery costs and paid recovery. No voluntary imbalance positions. The control projects the archived C capacity orders into the same full-call protection rules. The annual economic C has different limits.

**2026 delivery dates** include 3–7, 9, 11–14, 17–21 and 24 August, then 1–5, 7–8 and 10–11 September. All four cases retain the same 25 days, including cancellations and no orders. The 25 days are a subset of the 254 exposed dates. Never add these results to that total.

## Primary comparison

Auction fills use the same public simulation for IDA1–3. Orders use forecast quantiles and scenarios with a 1% opposing volume cap, 50% marginal acceptance, 0.1 MW lots and €0.10/MWh fees. No continuous orders earn credit without private access. Enabling continuous has no effect in this panel. With neither optional execution assumption, both additions reduce to core.

| Additional access | Projected C | Refined net | Change from refined core | Matched hindsight | Refined gap | Captured |
|---|---:|---:|---:|---:|---:|---:|
| None | €160,299.66 | €181,969.46 | €0 | €219,370–227,074 | €37,401–45,104 | 80.14–82.95% |
| IDA1 | €159,802.82 | €168,452.54 | −€13,516.91 (−7.43%) | €219,370–229,509 | €50,918–61,056 | 73.40–76.79% |
| Continuous | €160,299.66 | €181,969.46 | €0 | €219,370–227,074 | €37,401–45,104 | 80.14–82.95% |
| Both | €159,802.82 | €168,452.54 | −€13,516.91 (−7.43%) | €219,370–229,509 | €50,918–61,056 | 73.40–76.79% |

The [totals](multistage-event-totals.csv) use unrounded cash. The [daily file](multistage-event-daily.csv) contains all 600 distinct controller, date, permission and stress combinations. Its continuous-enabled rows are print sensitivities. The primary panel uses the corresponding core or IDA1 row. In the daily file, eligible means eligible for capacity at its bidding deadline.

## Why IDA1 lost money

The strategy submitted on 16 dates and filled 13.30 MWh on seven. Ten submissions prevented a reliable position update before aFRR capacity bidding. Six auctions were cancelled without a usable cancellation receipt, one cleared with an unusable clock and three had late reports. Dependent orders were withheld even when the final fill turned out to be zero. A cleared but untimed result was included in the eventual physical settlement. No subsequent trade depended on that result before confirmation.

Those ten dates account for **€13,149.93** of the decline. The other 15 lost €366.98. This split describes the observed outcomes and does not establish how a participant with prompt private notices would perform.

| Refined cash | Core | With IDA1 | Change |
|---|---:|---:|---:|
| Day-ahead | €150,338.09 | €150,338.09 | €0 |
| IDA1 | €0 | €3,282.89 | +€3,282.89 |
| IDA2 | €2,427.65 | €1,412.67 | −€1,014.98 |
| IDA3 | €3,323.76 | €1,262.88 | −€2,060.88 |
| aFRR capacity | €33,014.09 | €20,360.04 | −€12,654.05 |
| aFRR energy | €6,185.61 | €2,603.38 | −€3,582.23 |
| Scheduled mFRR | €677.50 | €677.50 | €0 |
| Residual settlement | −€8,948.44 | −€6,430.91 | +€2,517.53 |
| Wear and import fees | −€5,048.79 | −€5,053.99 | −€5.19 |

The decline was €7,406.40 in August and €6,110.52 in September. One day improved and 13 worsened. On 8 September, the worst day for both cases, profit fell from −€11.99 to −€169.59. The mean of the three lowest daily profits fell from €2,184.85 to €2,132.31. Half depth left −€13,403.76 against the matched core. A 20-minute receipt delay left −€13,516.91. See [monthly results](multistage-event-monthly.csv).

## Continuous print sensitivity only

Across the [25 usable dates](multistage-event-coverage.csv), 8,339,989 timed Spanish submissions and 1,624,945 timed Spain-linked trades preceded closure. Ignore 333,282 submissions and 96 trades lacking timestamps. On 10 August neither session had timed orders, so exclude the date in every case. The August cancellation archive removed 3,069 trades from settlement. Reconstruction matched all 37,215 nonzero Spanish hourly product prices to trades, with 37,187 within €0.01/MWh. Public timestamps cannot establish the trader's receipt time, queue position, executable spread or fill side. All dates precede the change to 96 rounds.

The sensitivity uses observed domestic prints and submission sizes at nine intraday decisions, followed by separate execution windows. Each new order protects every prior unconfirmed fill and both directions of pending service. No future print enters a bid. Only prints strictly through the limit by more than €2/MWh after latency qualify. Assume a limit-price transaction on up to 1% of volume. Cancellation affects settlement and can affect a past-price feature only when observable. Historical withdrawals, replacement orders and linkage to resting depth remain unknown.

| Refined sensitivity | Requested | Filled | Net | Change vs core | Matched hindsight | Captured |
|---|---:|---:|---:|---:|---:|---:|
| Add continuous | 4.225 MWh | 0.075 MWh | €181,973.14 | +€3.68 (+0.002%) | €219,370–227,184 | 80.10–82.95% |
| Add continuous and IDA1 | 1.950 MWh | 0 MWh | €168,452.54 | −€13,516.91 | €219,370–229,621 | 73.36–76.79% |

Only 6 and 7 August filled, producing €16.51 of continuous cash and €12.82 of extra settlement cost. Half depth with five seconds of latency and 0.5% participation reduced the incremental net to €0.87. The projected control gained €2.05 under base prints. With IDA1 neither controller filled any continuous order. This narrow order rule cannot estimate the whole market's value.

## Verification and reproduction

The archived DA plan is fixed within each policy. Hindsight may still optimize DA subject to the same €500 downside allowance, battery limits and endpoints. For each changed menu, rebuild the [outer optimization](../experiments/multistage_event_bounds.py) with new executable auction lots before capacity and new continuous lots after IDA3. The maximization bound relaxes some confirmation conflicts, pending orders, ramp and activation details. The feasible endpoint pools complete verified daily schedules across nested permission sets. Choosing no optional order remains possible. None of the additions improved that endpoint. Take the smaller of valid upper bounds from supersets. The resulting [intervals](multistage-event-bounds.csv) express uncertainty in the optimum. They cannot establish a precise increase in attainable hindsight profit. Stress comparisons use paired cash only.

The replay and validation took 74.64 seconds including setup, excluding event preparation and hindsight solves. The refined daily 95th percentile including archived DA compute ranged from 0.86 to 0.89 seconds with inputs prepared. The slowest continuous sizing took 0.015 seconds. Zero deadline or restoration fallbacks occurred. All 150 core replays matched the archived ledgers. Every simulated schedule passed meter, service, ramp, cash and charge checks. Private receipts, actual market access and dispatch telemetry remain external requirements.

Run from the study worktree with the private, hash-checked input archive, licensed solver and original locked rolling outputs. The saved-run check verifies all daily schedule hashes and committed CSVs.

```powershell
python -B -m experiments.multistage_event_report --archive ../..
python -B -m unittest discover -s tests -p "test_multistage_events.py"
```

For a replication, use a clean study directory with the original rolling outputs under runs/multistage/rolling-v1 and no event output folders. Solver time limits can change the upper bounds. The replication checks the economic results, dates and lower witnesses separately from timings and solver bounds.

```powershell
python -B -m experiments.multistage_events --archive ../..
python -B -m experiments.multistage_event_bounds --archive ../..
python -B -m experiments.multistage_event_replay --archive ../..
python -B -m experiments.multistage_event_report --archive ../.. --replicate
```
