# BESS Optimizer

Local research platform for standalone battery dispatch in mainland Spain. The first milestone replays the day-ahead market and exposes historical IDA1, IDA2 and IDA3 results for inspection.

## Open the dashboard

From PowerShell in the project directory:

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard.py
```

The dashboard opens at `http://127.0.0.1:8501`. Compare cumulative net trading P&L, downside CVaR, forecast coverage, interval dispatch, state of charge, and auction outcomes. The data and backtest outputs are stored under `data/` and `runs/`.

## Reproduce the first milestone

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e '.[analysis]'
.\.venv\Scripts\python.exe -m bess_optimizer.omie --start 2025-10-01 --end 2026-10-31
.\.venv\Scripts\python.exe -m bess_optimizer.fundamentals --start 2025-09-28 --end 2026-10-31
.\.venv\Scripts\python.exe -m bess_optimizer.backtest --solver highs
.\.venv\Scripts\python.exe -m bess_optimizer.backtest --solver highs --forecast-mode rolling --output runs/day_ahead_rolling
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

The fundamentals command reads `ESIOS_API_KEY` from the process environment. OMIE and MIBGAS use public archives. Repeated runs reuse cached source files. Use `--refresh` to re-download.

- [OMIE archive](https://www.omie.es/en/file-access-list) and [file specifications](https://www.omie.es/sites/default/files/2025-09/formato_ficheros_inf_pub_137.pdf). The manifest records source URLs and SHA-256 hashes. UTC delivery times distinguish the two repeated local hours at the autumn clock change.
- Two older hourly clearing files are empty in the OMIE archive. With `ESIOS_API_KEY` available, the downloader recovers their Spanish prices from ESIOS after verifying the delivery periods and, for the hourly auction reported at quarter-hour resolution, that all four prices agree.
- [ESIOS forecast catalogue](https://www.esios.ree.es/es/previsiones-os) and [API documentation](https://api.esios.ree.es/). The backtest uses the dedicated D+1 demand, wind and photovoltaic forecast series. It assumes the scheduled publication before the day-ahead gate. The indicator response does not supply per-record forecast issue timestamps.
- [MIBGAS archive](https://www.mibgas.es/en/file-access) and [index publication timing](https://www.mibgas.es/index.php/es/cccontent/faqs). The gas feature uses the index for the previous delivery day relative to the power delivery date, to stay behind the power auction gate. The archive contains delivery dates and does not provide point-in-time revisions.

## Scope of the results

The holdout is August through October 2026. The model fits on October 2025 through May 2026 and uses June and July 2026 for calibration. The rolling variant then recalibrates using earlier cleared delivery dates. Scenario paths resample daily calibration residual ranks and apply the forecast quantiles.

The reference asset has 20 MW import and export, 40 MWh usable capacity, 95% efficiency each way, and the same 20 MWh state of charge at both ends of each delivery day. The benchmark assumes price-taking day-ahead execution and includes €5 per discharged MWh of indicative wear. Import and export charges can be supplied with `--import-cost` and `--export-cost`. The default rates are zero. Asset-specific Spanish tax, tariff, and settlement treatment still needs validation. Intraday trading decisions, bid fills, imbalance dispatch, continuous intraday, and balancing are outside this benchmark.

HiGHS runs the current backtest. Install the `gurobi` extra and supply a valid license to use Gurobi. The default solver selection checks Gurobi and falls back to HiGHS when unavailable.
