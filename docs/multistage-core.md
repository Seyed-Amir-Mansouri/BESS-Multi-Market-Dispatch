# Battery dispatch across 254 dates in mainland Spain

**Keep the current two-day strategy.** The final design earned **€50,017.55 more than control C (+4.84%)** in the complete historical comparison. It lost €1,921.79 during design and earned less on the worst days. Both linked policies failed the predeclared downside requirement. Neither qualifies for promotion or for an independent evaluation slot.

These are simulations for a **20 MW / 40 MWh** battery across **254 nonconsecutive delivery dates from 1 November 2025 through 21 September 2026**. Both date sets were previously examined. The results are neither an annual return nor independent performance evidence. The study covers DA, IDA2, IDA3, aFRR capacity and mandatory energy, scheduled mFRR, residual settlement and battery costs. Control A omits scheduled mFRR. IDA1 and continuous intraday require separate comparisons on the verified event dates.

[Exact dates and eligibility](multistage-coverage.csv) · [Results and energy volumes](multistage-core.csv) · [Monthly cash](multistage-months.csv) · [Stress tests](multistage-stress.csv) · [Runtime and forecast errors](multistage-timing.csv) · [Feasible hindsight cash](multistage-reference.csv) · [Definitions and controls](multistage-interpretation.md)

## Net profit and downside

| Dispatch policy | After-cost net | Change from C | Mean of worst 26 days | Share of matched hindsight |
|---|---:|---:|---:|---:|
| A, no scheduled mFRR | €1,032,269 | −€631 | €537 | Different permissions |
| C, economic control | €1,032,900 | — | €539 | Different reserve constraints |
| Earlier coordination, €500 budget | €1,075,384 | +€42,485 | €427 | 75.87–80.14% |
| Simple DA selector | €1,040,945 | +€8,045 | €444 | 73.44–77.58% |
| Linked planning | €1,079,226 | +€46,326 | €447 | 76.14–80.43% |
| Linked planning with downside and concentration penalties | **€1,082,917** | **+€50,018** | **€484** | **76.40–80.71%** |

The earlier €500 coordination and the three new policies have the same quote menu, full-call protection, charge handoffs and wholesale risk limit. Pooling complete verified schedules improved the feasible hindsight witness to **€1,341,803.83**. The unchanged solver upper bound is **€1,417,461.58**. The final policy's gap is **€258,886.34–€334,544.08**. It reduced that gap by €7,533.05 compared with the earlier €500 coordination. No denominator from that comparison is assigned to C, which uses a different offer menu and repeated-call rule.

| Delivery period | Dates | C | Final policy | Change | Positive months | Mean of worst 10%, C → final |
|---|---:|---:|---:|---:|---:|---:|
| 1 Nov 2025 – 30 Apr 2026 | 145 | €442,517 | €440,595 | −€1,922 (−0.43%) | 2/6 | €440 → €280 |
| 1 May – 21 Sep 2026 | 109 | €590,383 | €642,323 | +€51,939 (+8.80%) | 5/5 | €2,026 → €2,395 |
| All dates | 254 | €1,032,900 | €1,082,917 | +€50,018 (+4.84%) | 7/11 | €539 → €484 |

November through February all lost money relative to C. March through September were positive. The later dates were replayed after the [decision rules were locked](multistage-rolling-lock.json). Those results cannot reverse a design rejection. The final policy lost to C on 103 individual dates. On the worst day, 8 January 2026, it made −€1,568.41 versus −€1,242.93 for C. Removing August, its strongest month, leaves a gain of €35,198.20. The paired resampling interval for the complete net difference is approximately +€21,419 to +€80,623. This interval does not account for design selection, missing days or unobserved market access.

## Sources of the change

| Cash contribution | C | Final policy | Change | Feasible hindsight |
|---|---:|---:|---:|---:|
| Day-ahead | €1,042,786 | €1,016,790 | −€25,997 | €1,057,209 |
| IDA2 | €336 | €5,490 | +€5,153 | −€2,665 |
| IDA3 | €215 | €5,849 | +€5,634 | €16,467 |
| aFRR capacity | €64,881 | €134,222 | +€69,341 | €255,024 |
| Mandatory aFRR energy | −€1,109 | €11,507 | +€12,617 | €101,872 |
| Scheduled mFRR | €1,068 | €2,724 | +€1,656 | €13,835 |
| Imbalance settlement | €2,413 | −€15,965 | −€18,379 | −€21,263 |
| Battery costs and final import fees | −€77,691 | −€77,699 | −€8 | −€78,675 |
| **Total** | **€1,032,900** | **€1,082,917** | **+€50,018** | **€1,341,804** |

All totals use unrounded daily values. The control and final program earned €63,771.70 and €145,729.55 respectively in combined aFRR cash. Of the remaining gap to the feasible schedule, €211,166.80 is attributable to aFRR payments. Those payments depend on the whole portfolio. Counting them as profit available independently would ignore displaced wholesale activity, physical delivery and closing costs.

Holding C's day-ahead program fixed and changing later rules raised net to €1,037,964.30. Changing the earlier schedule under those same later rules contributed another **€44,953.19**. This ordering of the comparison suggests that protecting energy and power before the wholesale auction drove most of the gain. It also exposed the battery to losses when expected reserve value did not materialize.

The final policy traded 32,340.70 MWh gross in DA, 30.78 MWh in IDA2 and 32.83 MWh in IDA3. It received 6,552 upward and 7,971 downward MW-quarters of aFRR capacity, delivered 127.20 MWh of activated aFRR and 21.75 MWh of scheduled mFRR, and used 199.08 MWh of corrective energy. Imbalance payments arose from that physical correction.

## Sensitivities, forecast quality and execution

| Execution assumption | Final net | Difference from earlier €500 coordination under the same assumption |
|---|---:|---:|
| Base | €1,082,917 | +€7,533 |
| Half auction and scheduled executable depth | €1,082,222 | +€7,426 |
| Delayed position and award confirmations | €1,082,171 | +€7,543 |
| Scheduled mFRR off | €1,082,385 | +€8,949 |

The adverse surcharge of €10 per additional activated MWh on each date leaves +€48,889.85 versus ordinary C. Separate delayed and reduced-depth replays of the original C have not been established. The [stress comparison](multistage-stress.csv) uses the matching coordination policy and a reduced control with the same full-call safeguard. Results against that reduced control cannot establish superiority over ordinary C.

On the 206 dates with timely DA confirmation, the final policy expected €160,128.57 of capacity payments and earned €134,222.08. Its daily mean absolute error was €374.92, compared with €433.85 in the first linked design. It projected 16,398 MW-quarters and received 14,523. These forecast errors apply to selected bids. They do not measure capture.

The median time for daily feature assembly and the refined replay was 0.710 seconds. The 95th percentile was 1.025 seconds and maximum 1.406 seconds. No refined DA, reserve, IDA or restoration fallback occurred. All 254 closing errors were below 0.000001 MWh. Replaying all branches and stresses on the 109 later dates took 278 seconds including setup and verification. Original training, fetching and preparing source archives, exchange acknowledgments and telemetry were outside the daily measurements.

The analysis uses public clearing curves, simulated acceptance, a seven-day delay for the added historical service features, reconstructed activation and modeled settlement. Source revisions and private execution times remain unverified. A valid prospective test requires timestamped inputs and decisions, eligible participant access and a separately qualified policy. The untouched March–May 2028 period remains reserved.

## Reproduction

Use the project Python environment, licensed Gurobi and the private original workspace as the archive root. The [trial description](multistage-linked-design.md) and [refinement](multistage-refinement.md) explain the policy details. To verify the original local run from the study worktree, use the four pinned design and later output sets.

```powershell
python -B -m experiments.multistage_core --archive ../.. --study runs/multistage
python -B -m unittest discover -s tests -p "test_multistage*.py"
```

For a clean replication, choose unused folders. The final command verifies the new economic tables against the committed results. Machine timings may differ. The input archive is required and excluded from Git.

```powershell
New-Item -ItemType Directory -Path runs/reproduction
python -B -m experiments.multistage_selector --archive ../.. --daily runs/reproduction/selector-design-controls.csv
python -B -m experiments.multistage_replay --archive ../.. --target runs/reproduction/linked-design-v1
python -B -m experiments.multistage_refinement --archive ../.. --target runs/reproduction/refined-design-v1
python -B -m experiments.multistage_rolling --archive ../.. --target runs/reproduction/rolling-v1
python -B -m experiments.multistage_core --archive ../.. --study runs/reproduction --replicate
```
