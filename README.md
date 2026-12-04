# BESS Optimizer · Multi-Market Battery Trading Tool

**Day-Ahead · Intraday Auctions (IDA1–3) · Continuous Intraday · aFRR Capacity & Balancing Energy**

A machine-learning-enabled model predictive control tool for battery trading and dispatch, with backtesting on real historical market data.

Plan how much energy to commit day-ahead, how much charge to carry overnight, and where to leave room for intraday trading or reserve. Configure the battery and its costs, review the proposed schedule, and see how each market contributes to net profit.

## How the tool makes decisions

1. **Quantile forecasting.** LightGBM quantile regression estimates a range of prices for each delivery interval.
2. **Monte Carlo scenarios.** The tool samples historical forecast-error patterns to generate price paths that preserve how prices move together across intervals.
3. **Rolling optimization.** The optimizer plans two days ahead, commits the first day in the backtest, and replans from the battery’s carried charge. Later decisions account for confirmed trades and remaining battery capacity.
4. **Risk management.** Intraday bidding uses conditional value at risk (CVaR) to account for poor outcomes in the scenario set. The day-ahead pilot screens schedules for downside cash risk. Power, state-of-charge, and reserve limits constrain the decisions.

The operator workflow checks input timestamps and dispatch feasibility at 15-minute resolution. Its dashboard shows scheduled power, state of charge, market cash, and operating costs. The delivery audit reconciles owner-provided fills, meter readings, and settlement records. [Owner pilot guide](docs/owner-pilot.md)

## Historical backtest results

The final pilot strategy earned **€1.58 million after modeled costs** in the 365-day day-ahead and IDA1–3 backtest. The day-ahead-only backtest captured **89.63% of matched perfect-foresight net profit**.

![Backtest net profit as a share of perfect foresight across five Spanish market configurations](docs/figures/bess-final-pilot-profit-capture.png)

| Markets enabled | Backtest delivery dates and coverage | Pilot net profit | Perfect-foresight net profit | Share captured |
|---|---|---:|---:|---:|
| Day-ahead only | 1 Nov 2025–31 Oct 2026 | €1,582,269.45 | €1,765,364.55 | **89.63%** |
| Day-ahead + IDA1–3 | 1 Nov 2025–31 Oct 2026 | €1,583,512.69 | €2,452,724.45–€2,604,429.40 | **60.80%–64.56%** |
| Day-ahead + IDA1–3 + continuous intraday | 2 Mar–1 Sep 2026 · 184 days | €849,960.95 | €975,589.59–€1,374,090.97 | **61.86%–87.12%** |
| Day-ahead + IDA1–3 + aFRR capacity and balancing energy | 18 Jul–23 Oct 2026 · 98 days, 41 reserve-eligible | €679,885.84 | €884,852.92–€1,156,371.70 | **58.79%–76.84%** |
| Day-ahead + IDA1–3 + continuous intraday + aFRR | 1 Jul–31 Aug 2026 · 62 days, 24 reserve-eligible | €367,116.52 | €503,104.29–€690,491.12 | **53.17%–72.97%** |

Each row uses a perfect-foresight comparison with the same delivery dates, battery limits, and modeled costs. Perfect foresight has advance knowledge of historical market outcomes. A range reflects a verified feasible result and the solver’s upper bound. [Full backtest results](docs/pilot-performance.md) · [Separate-market backtests and reproduction steps](docs/market-scope-replay.md)

## Backtest data and market coverage

The backtests use real historical market records from mainland Spain, including OMIE auction prices and continuous trade prints, Red Eléctrica’s ESIOS data, and published aFRR capacity and activation records. The backtest uses those observations to simulate the battery’s bids, fills, and reserve delivery.

The reference asset is a **20 MW / 40 MWh battery**. Power limits, usable capacity, round-trip efficiency, wear, fees, and taxes are configurable. Applying the tool in another country involves adapting market gates, tradable products, and settlement rules alongside the local data feeds.

## Run the web dashboard

1. Install **Python 3.11 or later** on Windows.
2. Clone this repository or select **Code → Download ZIP** on GitHub and extract the ZIP.
3. Double-click **Launch Dashboard.bat** in the project folder. It creates a virtual environment, installs the dependencies, and opens the dashboard in your default browser. The first run needs internet access. Keep the launcher window open while you use the dashboard.

In **New backtest**, enter your battery settings, select markets and delivery dates, and choose a data source. Completed reports show net profit, comparison with perfect foresight, market contributions, and the battery schedule.

For manual setup, run the following from PowerShell in the project folder.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e '.[analysis,afrr]'
.\.venv\Scripts\python.exe -m bess_optimizer.pilot dashboard --open-browser
```

See the [owner pilot guide](docs/owner-pilot.md) for historical data and ESIOS token setup, and the [backtesting guide](docs/replay-guide.md) for how to reproduce a run.

## Pilot status

The tool prepares schedules for operator review. The operator retains control of market orders and battery dispatch. Live operation requires site-specific validation of data feeds, market access, battery controls, and settlement. The reported pilot strategy is scheduled for a [frozen prospective evaluation from 1 March to 31 May 2027](docs/pilot-validation-plan.md).
