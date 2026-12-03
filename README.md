# Battery Storage Optimization for Day-Ahead, Intraday Auctions (IDA1–3), Continuous Intraday, and aFRR

How much should a battery commit in the day-ahead auction? How much capacity should it save for later markets? This project tests those decisions against historical prices, trades, and activation data. The dashboard shows where the battery earned money, what it paid in costs, and how much profit it left on the table.

The reference case is a 20 MW / 40 MWh battery in mainland Spain. You can change the battery size, efficiency, charging limits, wear costs, and applicable fees and taxes. The current market rules and data adapters are for Spain. Other regions need their own data and market rules.

The optimizer supports day-ahead, IDA1-3, continuous intraday, and aFRR capacity and balancing energy. Full-year historical backtests with rolling two-day lookahead captured **85.8% of perfect-foresight net profit in day-ahead trading** and **58.5-61.9% across day-ahead and the three intraday auctions**, with additional combined replays incorporating continuous trading and aFRR.

## Markets covered

- **Day-ahead and IDA1–3** · Forecast prices, schedule the battery, and revise its position as auction results arrive.
- **Continuous intraday** · Test orders against historical transactions with limits on fill price and volume.
- **aFRR** · Study reserve capacity awards, balancing energy, activation, and the cost of restoring the battery's state of charge.

## How the Proposed Multi-Market Battery Dispatch Tool Works

1. **Forecast prices and uncertainty.** LightGBM estimates lower, middle, and upper price quantiles for each 15-minute period. The tool calibrates those quantiles using earlier forecast errors. Each decision uses the information available at the modeled market deadline.
2. **Turn the forecasts into market scenarios.** Monte Carlo sampling uses historical forecast-error patterns to generate price paths. Prices can move together across quarter-hours and, in joint studies, across markets. The optimizer considers all paths together to choose one set of bids for the current auction.
3. **Choose bids after costs and risk.** Pyomo solves the bidding problem with Gurobi or HiGHS. It accounts for partial fills, market volume limits, battery power, state of charge, efficiency, wear, and configured fees and taxes. CVaR gives extra weight to poor profit outcomes.
4. **Look two days ahead. Commit one day at a time.** The day-ahead optimizer plans two consecutive delivery days. It selects bids for **Day 1** and uses **Day 2** to decide how much energy to carry past midnight. At the next day-ahead auction, the window rolls forward and Day 2 is planned again with updated forecasts.
5. **Update the plan at IDA1, IDA2, and IDA3.** Cleared trades stay in the battery's position. As more information becomes available, the optimizer revises bids for delivery periods still open while respecting the overnight charge target. Separate replays cover continuous intraday trading and aFRR capacity, energy bids, and activation.
6. **Measure the result.** The Streamlit dashboard shows bids, fills, state of charge, and net profit. It compares the strategy with perfect foresight, which estimates what the same battery could have earned with advance knowledge of market outcomes under the same modeled costs and constraints.

## Get started

Use Python 3.11 or later. From PowerShell in the project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e '.[analysis]'
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

### Data and first backtest

The Spanish replay uses OMIE market files, Red Eléctrica's ESIOS API for power-system forecasts and imbalance prices, and MIBGAS data for gas prices. Set `ESIOS_API_KEY` in your local environment and follow the [data download steps](docs/replay-guide.md#reproduce-the-first-milestone).

Once the files are in place, run the day-ahead backtest and open the dashboard:

```powershell
.\.venv\Scripts\python.exe -m bess_optimizer.backtest --solver highs
.\.venv\Scripts\python.exe -m streamlit run dashboard.py
```

Open the dashboard at http://127.0.0.1:8501 and select the day-ahead backtest.

For asset settings, other market replays, and reconciliation with operator records and settlement statements, see the [replay and validation guide](docs/replay-guide.md).

## Before live use

Use data licensed for your intended use. Verify the connection charges, taxes, and battery warranty assumptions for the actual asset, then reconcile the modeled trades with its order, meter, and settlement records. Historical fills are simulations. Market data and API credentials are managed locally.
