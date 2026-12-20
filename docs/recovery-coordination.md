# Coordinating the two-day battery plan with balancing markets

## Design trial 1

Use the [registered development partition](recovery-study-protocol.json). The first 145 dates range from **1 November 2025 through 30 April 2026**. The design comparison includes day-ahead, IDA2, IDA3, aFRR capacity and mandatory energy, scheduled mFRR and signed residual settlement. The two-day control A omits mFRR. Control C includes the existing protected mFRR service. IDA1, continuous intraday, voluntary aFRR, direct mFRR and redispatch remain disabled. Keep the 20 MW / 40 MWh battery, original daily endpoints and all frozen cost parameters.

| Case | Net profit | Change from A | Worst day | Mean of worst 15 |
|---|---:|---:|---:|---:|
| A | €442,286 | — | −€1,243 | €440 |
| C | €442,517 | +€231 | −€1,243 | €440 |
| Coordinated | €439,611 | −€2,675 | −€1,655 | €268 |
| Coordinated with half IDA and scheduled depth | €439,439 | −€2,847 | −€1,655 | €268 |
| Coordinated with delayed confirmations | €439,193 | −€3,093 | −€1,655 | €268 |
| Same coordinated plan without scheduled mFRR execution | €438,877 | −€3,409 | −€1,655 | €268 |

The stress rows change the candidate's execution relative to ordinary A. They measure its exposure. They do not reconstruct an alternative stressed control. Removing scheduled mFRR retains its opportunity cost in the plan. Adding its execution contributed €734 net here.

| Market or cost | A | Coordinated |
|---|---:|---:|
| Day-ahead | €456,966 | €453,217 |
| IDA2 | €326 | €1,481 |
| IDA3 | €206 | €1,076 |
| aFRR capacity | €34,059 | €34,741 |
| Mandatory aFRR energy | €424 | €213 |
| Scheduled mFRR energy | €0 | €1,771 |
| Closing imbalance | €837 | −€1,853 |
| Wear and import fees | −€50,533 | −€51,035 |

**Reject this version.** It lost 0.60% against A. Only January and April improved. Downside deteriorated. December alone lost €3,402. Balancing opportunities are real in the modeled books, but the planner gave up more wholesale and restoration value than it earned back. A portfolio hindsight recalculation is needed for the changed actions before quoting profit capture.

## Causal sequence and delivery protections

1. Reproduce the signed two-day baseline, 32 first-day forecast scenarios, dated reserve forecasts and lagged utilization. The first stage sees only these forecasts and fixed charge obligations. A Gurobi model chooses the DA adjustment and expected MW. Binary decisions prevent simultaneous charge and discharge. The lower 10% scenario cash change against the signed schedule is limited to a €500 loss. The DA objective uses the median price, half the prior capacity score after a utilization penalty and the better of that score or a protected mFRR spread proxy for the first 10 MW. The latter uses scenario DA spreads and a 10% opportunity weight. Neither term is a booked payment.
2. With the DA position confirmed before the reserve gate, allocate whole MW to high-valued quarters subject to mode, nameplate, full-call cumulative exposure and ability to restore the charge. The initial priority is 75% of the gate median less €10/MWh on lagged utilization and the scheduled option value. Offer at the 25th percentile with a one-cent minimum. Re-clear against the published curves with the [control's fixed volume and tie convention](recovery-afrr-standalone.md). Later acceptance is never an input to an earlier decision. Protect 100% of every submitted MW and then every accepted MW, including consecutive full calls without assumed offsets.
3. At the backup deadline use the known DA schedule and older signed spreads to price the mandatory MW. Guarantee a noncrossing energy price on each active side. The energy price stays fixed and the quarter's historical utilization proxy applies when its effective price qualifies. IDA2 and IDA3 cannot change a slot with an aFRR award. Use the existing IDA scenario prices, historical liquidity and signed replacement costs. IDA3 covers only the afternoon. Preserve an independent 2 MWh directional envelope per auction. Check every all-sale and all-purchase extreme before submitting 0.1 MW lots. Later wholesale activity waits for publication of earlier results.
4. Before 23:00 use the confirmed schedule and allocate the entire available approved mFRR tranche chronologically. At T−27 minutes update against confirmed assignments with prior unconfirmed offers still committed. Keep both ramp shoulders away from aFRR activity. Before IDA3 is known, withhold afternoon mFRR power and reserve the maximum allowed IDA3 energy adjustment. Release only against the actual confirmed schedule. Apply a 10 MW tranche, scheduled-only protected prices and limited depth. Model the ramps and settlement adjustments in the [scheduled study](recovery-mfrr-standalone.md). The delayed run applies 20-minute receipt assumptions and retains two previous mFRR quarters at risk. The base case retains one.
5. The last five slots are free of balancing awards and IDA changes. Use [dynamic charge recovery](recovery-dispatch-design.md) on the actual stored energy. The model debits wear, scheduled import fees and the signed residual correction, keeping instructed energy and ramp adjustments out of imbalance. The independent replay reconstructs ramp integrals, both directional bounds, partial-fill extremes, pending offers, cash and final inventory.

The input snapshot took 252 seconds, including the shared archived forecasts, input checks and reconstruction of the capacity books. Median first-stage solve and validation time was 0.20 seconds. Median replay including that solve was 0.23 seconds. The longest replay among 580 cases was 0.54 seconds. Archived forecasts and simulated outcomes are separate from live inference and messaging. No measured latency here proves live readiness.

## Limitations and one registered refinement

All 580 schedule checks passed, with no modeled shortfall or closing failure. At the reserve gate 114 dates had an eligible DA receipt. **On 16 of 145 dates, public DA confirmation was missing or arrived after the first scheduled movement.** The frozen replay convention assumes a fully executed DA wholesale position. We allow subsequent activity only after confirmation, and keep all dates for comparability. A historical day-ahead schedule is insufficient evidence of the private operator receipt and dispatch time. Actual order confirmation, the ability to track simultaneous obligations, legal and contractual authority for charge correction, and replacement liquidity need participant validation. No live-use claim follows.

Among the eligible dates the weekend downward reserve score on the proposed MW was €33,231 before DA and €5,929 at the later gate. The former uses the existing weekend tail weighting, the latter the gate median. They are different scoring conventions. The first strategy discarded much of the earlier weekend ordering and concentrated its limited energy into a few periods. Weekend downward capacity receipts fell from €20,673 to €11,573 despite more MW submitted. A larger weekday upward contribution did not compensate for wholesale and correction exposure.

Use the protocol's **single refinement** to carry the pre-DA capacity signal into later bid ranking, diversify the directional exposure across periods with decreasing marginal priority and tighten the scenario downside limit to €100 against the signed plan. Keep public allocation, activation, mandatory delivery guards, eligible markets, battery and costs fixed. Evaluate that change on the same design cohort before freezing rolling checks. Do not select any parameter using the rolling outcomes.

## Design trial 2 and rolling decision

The [rolling lock](recovery-rolling-lock.json) records the source hashes and exclusions before opening the later segment for these decisions. The revision reduced the DA downside budget from €500 to €100, gave full priority to the first 5 MW and one-quarter priority to additional capacity, and averaged the before-DA score with the later capacity median at bid ranking. Prices remained at the same gate quantile. The design decision follows the combined change. These figures cannot identify the separate causal effect of each adjustment.

| 145 dates | A | Original coordinated trial | Revised coordinated trial |
|---|---:|---:|---:|
| DA cash | €456,966 | €453,217 | €463,440 |
| aFRR capacity | €34,059 | €34,741 | €20,754 |
| Net after all markets and costs | €442,286 | €439,611 | €434,761 |
| Net change from A | — | −€2,675 | −€7,524 |
| Revised execution with lower depth | — | €439,439 | €434,762 |
| Delayed receipt stress | — | €439,193 | €434,338 |
| Mean of worst 15 days | €440 | €268 | €343 |

Both coordinated versions fail the design criteria. Preserve both solely for the fixed chronological comparison. Only the [recovery timing change](recovery-dispatch-design.md) remains eligible for consideration. No further tuning on either segment. Changes to DA and capacity exposure initially recovered €681 more gross capacity than A but had poor downside. A tighter DA constraint and a less concentrated reserve schedule then lost €13,306 in capacity relative to A. This is a material trade-off even before charging for more demanding execution assumptions.

Both design runs reached the optimizer tolerance on all 145 days. After adding input-failure fallback checks, all 580 original schedules reproduced their original net profit to the saved precision. Independent cash and delivery checks passed on all 1,160 schedules across the two versions.

## Reproduction from the archived local inputs

    .\.venv\Scripts\python.exe -B -m experiments.recovery_coord_inputs
    .\.venv\Scripts\python.exe -B -m experiments.recovery_coord_study
    .\.venv\Scripts\python.exe -B -m experiments.recovery_coord_verify
    .\.venv\Scripts\python.exe -B -m experiments.recovery_coord_study --revised --output runs/recovery-study/coord-revised-v2
    .\.venv\Scripts\python.exe -B -m experiments.recovery_coord_verify --folder runs/recovery-study/coord-revised-v2
    .\.venv\Scripts\python.exe -B -m unittest -q tests.test_recovery_coord

The input builder uses the existing replay environment including its local study modules and nonpublic archives. It saves dated arrays under runs/recovery-study/decision-inputs-v1/design. The first study outputs are in runs/recovery-study/coord-design-v1. The verified repeat and revision are in coord-original-v2 and coord-revised-v2. The checks compare source and artifact hashes before opening the attributed decisions. Use a fresh output directory for another run.
