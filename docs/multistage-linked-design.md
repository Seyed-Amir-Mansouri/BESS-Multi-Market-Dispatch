# Linked scheduling and reserve bids on the design window

**Decision — reject the first linked policy.** It raised capacity cash by €12,210.33 and scheduled balancing cash by €2,018.60 versus C. Total net fell by €1,099.11 (0.25%) as the plan gave up day-ahead cash and paid more for charge restoration. The average of the worst 15 days fell by €176.55. No change to owner settings.

All amounts below use the same 145 nonconsecutive design dates from **1 November 2025 through 30 April 2026**. [Date inventory](multistage-coverage.csv) · [Full results](multistage-design.csv) · [Protocol](multistage-protocol.json). These dates have prior exposure.

## What caused the first capacity loss?

Keep C's day-ahead position fixed on all 114 days with timely DA confirmation. The other 31 dates have zero capacity bids. Replay the registered 25th percentile quote at whole-MW sizes and re-clear the public auction. The first two rows use C's existing repeated-duty guard, which includes one full call. The last two require every submitted quarter to be fully deliverable in each direction and keep the last five quarters for replenishment.

| Capacity-only diagnostic | Upward cash | Downward cash | Total | Downward MW-quarters awarded |
|---|---:|---:|---:|---:|
| C, historical bid menu | €4,443.18 | €29,616.23 | €34,059.41 | 5,966 |
| C quantities, common quote | €4,147.83 | €28,237.31 | €32,385.14 | 5,047 |
| C quantities reduced to fit the stricter rule at the common quote | €2,454.05 | €9,295.09 | €11,749.14 | 2,683 |
| First trial, independent allocation at the common quote | €2,855.77 | €18,804.00 | €21,659.77 | 7,609 |

The projection retained the highest forecast medians and cut C's quantities on 76 days. It shows the cost of that particular reduction scheme. It cannot establish the minimum cost of protection. The first trial recovered some of the lost volume, yet earned only €2.47 per awarded downward MW-quarter versus €4.96 for C. Bidding more MW did not resolve the pricing problem. This diagnostic uses capacity payments only. It excludes activation and replacement energy.

## What changed?

The two-day schedule supplies the starting plan and both charge targets. The new day-ahead solver splits the 32 price paths into two equally sized groups by the final hour's price. Both use a **single day-ahead schedule**. Each group can reserve different amounts of the remaining power and energy for later actions. The model prices aFRR capacity, conditional activation, IDA2, IDA3 and scheduled mFRR against the value of restoring charge. It cannot count the same MW twice. The conditional values use a continuous approximation. They never become orders.

The solver retains the €500 adverse-decile wholesale limit relative to the signed schedule and puts 10% weight on the lower tail. At the capacity gate it compares abstaining, fitting the original C offer quantities within safe limits, and reallocating whole MW by forecast service value after the opportunity cost of later markets. The gate uses the same fixed quote as the earlier €500 trial. Mandatory energy, independent auction orders, pending manual offers, ramp protection and actual meter settlement use the verified core execution rules. Restoration can only correct outstanding charge.

Capacity and energy scenarios use the previous 42 calendar days ending seven days before delivery. The earlier market CSV has no publication versions. **Seven days is an availability assumption** for its prices and quantities. Auction history also requires a valid public receipt before the current DA gate. The original signed forecasts and C's pre-clear quantities retain their own source and publication assumptions. The model uses lagged grid activation as an approximate duty signal and 10% access to indicative scheduled opportunities when valuing flexibility. Execution still requires actual modeled depth, a qualifying price and a confirmed position. No realized same-day activation, auction ladder or mFRR assignment is given to the DA solver. Public files cannot prove a private award or live response time.

## Comparable results

| Policy | Net | Difference from C | Mean of worst 15 days | Matched capture |
|---|---:|---:|---:|---:|
| Frozen C with scheduled mFRR | €442,516.61 | — | €439.73 | Separate action set |
| Original coordination with €500 budget | €439,610.71 | −€2,905.89 | €268.44 | 69.96–75.42% |
| C bids reduced to fit the trial rules | €419,910.20 | −€22,606.40 | €319.70 | 66.83–72.04% |
| C day-ahead bids with new later decisions | €437,810.42 | −€4,706.18 | €373.76 | 69.68–75.12% |
| Linked policy | €441,417.50 | −€1,099.11 | €263.18 | 70.25–75.73% |

Changing only the day-ahead decision under the new later rules added **€3,607.07**. The protected projection is a diagnostic control. Gaining €21,507.29 against that weaker comparator does not qualify as a gain over C. Compared with original coordination the linked policy added €1,806.78 under the same action limits. All calculations use unrounded daily values.

The original €500 [hindsight problem](recovery-reference.md) permits the same actions. Recheck each base schedule against the auction menus, activation envelope, manual depth and independent fills. Add better feasible schedules to the daily witness pool while preserving the original upper bounds. The resulting hindsight interval is **€582,853.32–€628,351.25**. The linked gap is **€141,435.83–€186,933.76**. No common capture ratio is assigned to the original C, which has different call protection and quotes.

| Cash source | C | Linked | Change |
|---|---:|---:|---:|
| Day-ahead | €456,965.63 | €441,886.19 | −€15,079.44 |
| IDA2 | €325.82 | €2,381.03 | +€2,055.21 |
| IDA3 | €206.43 | €1,415.71 | +€1,209.28 |
| aFRR capacity | €34,059.41 | €46,269.74 | +€12,210.33 |
| aFRR energy | €424.12 | €758.96 | +€334.84 |
| Scheduled mFRR | €179.46 | €2,198.06 | +€2,018.60 |
| Imbalance settlement | €896.57 | −€2,960.04 | −€3,856.61 |
| Battery costs and final import fees | −€50,540.83 | −€50,532.16 | +€8.68 |

The auction fees are already deducted from auction cash. Imbalance reflects physical restoration. There is no separate imbalance trade.

| Month | Linked net | Later rules at C's DA schedule vs C | DA effect under linked rules | Total change vs C |
|---|---:|---:|---:|---:|
| Nov 2025 | €97,836.37 | −€5,864.48 | +€2,250.33 | −€3,614.15 |
| Dec 2025 | €43,397.99 | −€3,724.22 | −€26.09 | −€3,750.31 |
| Jan 2026 | €42,846.68 | −€2,921.59 | +€5,150.36 | +€2,228.77 |
| Feb 2026 | €57,680.70 | −€140.87 | −€1,714.25 | −€1,855.11 |
| Mar 2026 | €87,174.94 | +€1,550.96 | −€442.34 | +€1,108.62 |
| Apr 2026 | €112,480.82 | +€6,394.02 | −€1,610.95 | +€4,783.07 |

The linked strategy trailed C on 81 dates. Its worst day was 8 January 2026 at −€1,620.58. Excluding April it lost €5,882.18 versus C. The seven-observation block bootstrap range for paired net changes was −€13,765 to +€11,957. The resampling unit is consecutive eligible observations and can span calendar gaps.

With confirmation delays net fell to €440,607.87, with half depth to €441,091.11 and with scheduled mFRR disabled to €441,043.37. The matched stress comparisons against the reduced C control are in the CSV. The unmodified C does not have identical stress runs here. Applying €10/MWh to positive daily increases in combined aFRR and mFRR activation lowered the gain versus C to −€1,861.13.

## Forecast error, execution and follow-up

For the selected capacity offers on the 114 eligible dates the model estimated €68,248.77 versus €46,269.74 earned, with €386.67 daily mean absolute error. It expected 9,341 MW-quarters awarded versus 7,994. These measure forecasting errors on selected offers. They are separate from the profit capture interval. The 31 dates with no timely DA confirmation lost about €2,203 versus C, more than the overall loss. Their actual confirmation status was unknowable before the DA bid.

All 1,305 schedules passed the execution checker. There were no restoration fallbacks and the maximum closing error was below 0.000001 MWh. All 145 linked DA solves reached tolerance. Median tape loading, feature assembly and linked replay took 0.576 seconds per date, with 0.987 seconds maximum. Input verification, shared setup, controls, stress runs and saved witnesses took 152 seconds in total. This excludes original model training and live data, exchange or device latency.

Use the one permitted refinement to reduce the value assigned to uncertain later bids and protect low-profit days. Do not select thresholds on rolling outcomes. IDA1 and continuous intraday remain outside this core and require their own matched comparison.

## Reproduction

Run in the study checkout with the private input workspace as the archive root and the project's Python environment with Gurobi. Choose unused output paths.

```powershell
python -B -m experiments.multistage_capacity --archive ../..
python -B -m experiments.multistage_replay --archive ../.. --target runs/linked-design
python -B -m experiments.multistage_results --archive ../.. --source runs/linked-design --csv runs/linked-results.csv
python -B -m unittest discover -s tests -p "test_multistage*.py"
```
