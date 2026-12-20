# Decision on the multistage battery strategy

**Keep the current two-day settings. Close the study with no promotion.** The final strategy made €50,017.55 more than economic control C on the 254 exposed dates. It lost €1,921.79 during design and reduced average profit on the weakest days. None of the three predeclared candidates qualifies for independent evaluation. There is no live execution claim.

| Mainland Spain, 20 MW / 40 MWh | Dates | Net | Difference from C | Mean of worst 10% |
|---|---:|---:|---:|---:|
| C, 1 Nov 2025 – 21 Sep 2026 | 254 | €1,032,899.94 | — | €538.86 |
| Final trial, 1 Nov 2025 – 30 Apr 2026 | 145 | €440,594.81 | −€1,921.79 | €280.42 |
| Final trial, 1 May – 21 Sep 2026 | 109 | €642,322.68 | +€51,939.35 | €2,394.75 |
| Final trial, full comparison | 254 | **€1,082,917.50** | **+€50,017.55 (+4.84%)** | **€483.60** |

These are nonconsecutive delivery dates. The [core report](multistage-core.md) provides the paired controls by period, [exact dates](multistage-coverage.csv), [market cash and volume](multistage-core.csv), [monthly results](multistage-months.csv), [execution stresses](multistage-stress.csv), [timing](multistage-timing.csv) and [forecast interpretation](multistage-interpretation.md).

## What changed

The [simple selector](../experiments/multistage_selector.py) used historical estimates to choose a day-ahead plan. [Linked planning](multistage-linked-design.md) priced later market opportunities under scenarios while requiring a single day-ahead decision. The [final design](multistage-refinement.md) penalized weak wholesale outcomes and concentrated reserve payments. Later bids used updated prices and positions subject to receipt, open-order, ramp and full-call constraints. No strategy used a tactical imbalance trade. No model was selected using the later outcomes.

**€44,953.19 of the net change came from rescheduling day-ahead** under the same subsequent rules. The remainder came from the later rules on C's day-ahead plan. Combined aFRR capacity and energy cash increased from €63,771.70 to €145,729.55, offset in part by lower wholesale receipts and additional restoration costs.

## Where battery flexibility ran out

On 206 dates with timely capacity access, consider each of the 91 service quarters and each direction separately. Require one extra full 1 MW call, all scheduled energy, protected earlier commitments, and the same terminal charge. The test respects the current charging or discharging mode and keeps the five closing quarters free. After scheduled mFRR, exclude its ramp shoulders. These counts are alternative ways to use the same battery. Never sum them as simultaneous commitments.

| Position or commitment | Upward quarters that fit | Downward quarters that fit |
|---|---:|---:|
| Original signed plan | 2,951 | 2,158 |
| C day-ahead schedule | 3,423 | 6,830 |
| Final day-ahead schedule | **6,363** | **3,205** |
| With every submitted aFRR bid protected | 0 | 0 |
| With actual simulated awards protected | 3,536 | 1,218 |
| After IDA2 | 3,465 | 1,317 |
| After IDA3 | 3,463 | 1,369 |
| With scheduled mFRR deliveries and shoulders | 3,444 | 1,358 |

The main constraint was energy through the rest of the schedule. Before capacity bidding, 10,556 upward and 13,112 downward quarters on the final plan had enough power but insufficient energy or empty storage. Power alone blocked 634 and 142 respectively. The full-call rule exhausted room for an additional whole MW in either direction at submission. Unsuccessful bids released some of that room, after the capacity gate had closed. Later rows measure physical headroom only. They cannot re-open that auction.

The [marginal calculation](multistage-headroom.csv) re-clears the auction at the registered quote. For each direction and constraint category it takes the single most valuable positive 1 MW increment on each date. For a first feasible upward MW, the sum of those daily best gross payments increased from €2,170.54 on C's plan to €3,650.16 on the final plan. Downward fell from €2,228.94 to €1,174.84. With all existing bids held, the comparable increments blocked by energy alone were €4,706.80 upward and €3,872.85 downward. These use hindsight to identify pressure on the constraints. They exclude the costs of making room, activation and restoring charge. They cannot be treated as available net profit.

Of €134,222.08 in [capacity payments](multistage-headroom-cash.csv), €108,389.02 came from upward and €25,833.06 from downward awards. Upward capacity alone earned €92,505.34 during the later 109 dates. The apparent benefit depends heavily on those market conditions.

## Decision against the registered screens

- The final policy achieved **76.40–80.71%** of matched hindsight, with a remaining gap of **€258,886.34–334,544.08**. The common feasible daily witnesses and upper bound place hindsight at €1,341,803.83–1,417,461.58. The gap narrowed by €7,533.05 against the prior €500 coordination policy. C uses a different reserve duty constraint and quote set. The matched gap against ordinary C remains unproven.
- The all-date gain survived removing the best month and the adverse activation surcharge. Only two of six design months improved, and mean profit in the worst 15 design days fell from €439.73 to €280.42. That fails the [protocol](multistage-protocol.json). The earlier selector and first linked design also lost money during design.
- Depth and delay sensitivities remained positive against the prior €500 policy and the protected projection of C. A corresponding stressed comparison against the original C is unavailable. Their results cannot substitute for that missing screen. The negative design decision is already conclusive.
- The [additional market test](multistage-events.md) used the same 25 days for core, IDA1, continuous and both. Adding IDA1 cost €13,516.91. In 10 cases public confirmations were late or unavailable before capacity bidding. Adding continuous alone earned €0 with unverified fills withheld and +€3.68 under a separate domestic print simulation. These results do not establish the value of live participant access.
- All measured paths met the modeled obligations and closing charge. [Fault injection](multistage-forward.md) verified 2,286 fallback decisions. Private fills, actual publication histories, telemetry, exchange response times and independent settlement reconciliation still require external evidence.

## What to do next

Preserve the frozen controls. If a separate objective is approved, prioritize observing participant order status and cancellation receipts before capacity closes, and testing the value of protecting charge in weak wholesale conditions on fresh development dates. Require an audited activation and recovery model before relaxing full-call protection. Do not select or tune on these 254 dates or on existing reservations. No candidate has been locked for the [untouched prospective test](multistage-forward.md).

## Reproduce the decision

Use the project environment, the isolated study checkout and the original private archive root. The [core](multistage-core.md), [event](multistage-events.md) and [prospective](multistage-forward.md) reports give the individual build commands and dependencies. For the saved runs use the following checks, which do not place orders or modify operating settings.

```powershell
python -B -m experiments.multistage_core --archive ../.. --study runs/multistage
python -B -m experiments.multistage_event_report --archive ../..
python -B -m experiments.multistage_headroom --archive ../..
python -B -m experiments.multistage_failures --archive ../..
python -B -m experiments.multistage_forward --check docs/multistage-forward-register.csv
python -B -m unittest discover -s tests -p "test_multistage*.py"
python -B -m unittest discover -s tests -p "test_recovery*.py"
```
