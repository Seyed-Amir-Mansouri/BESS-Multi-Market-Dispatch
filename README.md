# Battery Storage Optimization for Day-Ahead, Intraday Auctions (IDA1–3), Continuous Intraday, and aFRR

How much should a battery commit in the day-ahead auction? How much capacity should it save for later markets? This project tests those decisions against historical prices, trades, and activation data. The dashboard shows where the battery earned money, what it paid in costs, and how much profit it left on the table.

The reference case is a 20 MW / 40 MWh battery in mainland Spain. You can change the battery size, efficiency, charging limits, wear costs, and applicable fees and taxes. The current market rules and data adapters are for Spain. Other regions need their own data and market rules.

## Markets covered

- **Day-ahead and IDA1–3** · Forecast prices, schedule the battery, and revise its position as auction results arrive.
- **Continuous intraday** · Test orders against historical transactions with limits on fill price and volume.
- **aFRR** · Study reserve capacity awards, balancing energy, activation, and the cost of restoring the battery's state of charge.

LightGBM produces calibrated price quantiles. The scenario studies sample related price paths from historical forecast errors, and Pyomo solves the dispatch problems using HiGHS or Gurobi. Each decision uses the information available at the modeled market deadline. Check the [replay guide](docs/replay-guide.md) for the publication assumptions and data coverage of each study.

## Get started

Use Python 3.11 or later. From PowerShell in the project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e '.[analysis]'
.\.venv\Scripts\python.exe -m unittest discover -s tests
.\.venv\Scripts\python.exe -m streamlit run dashboard.py
```

Open the dashboard at http://127.0.0.1:8501. Once you have run a backtest, you can inspect individual trades, state of charge, net profit, and the gap to perfect foresight. The benchmark asks what the same battery could have earned with advance knowledge of the actual prices and fills, under the same modeled constraints and costs.

The [replay and validation guide](docs/replay-guide.md) covers data downloads, asset settings, solver options, and commands for each market. It also explains how to compare simulated orders and cash flows with operator records and settlement statements.

## Before live use

Use data licensed for your intended use. Verify the connection charges, taxes, and battery warranty assumptions for the actual asset, then reconcile the modeled trades with its order, meter, and settlement records. Historical fills are simulations. Market data and API credentials are managed locally.
