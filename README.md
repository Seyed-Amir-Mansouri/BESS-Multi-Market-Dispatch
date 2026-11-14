# BESS Optimizer

Local research platform for standalone battery dispatch in mainland Spain. Replay the day-ahead market and the first intraday auction, and explore the historical results for all three intraday auctions.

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
.\.venv\Scripts\python.exe -m bess_optimizer.ida1 --solver highs
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

The fundamentals command reads `ESIOS_API_KEY` from the process environment. OMIE and MIBGAS use public archives. Repeated runs reuse cached source files. Use `--refresh` to re-download.

- [OMIE archive](https://www.omie.es/en/file-access-list) and [file specifications](https://www.omie.es/sites/default/files/2025-09/formato_ficheros_inf_pub_137.pdf). The manifest records source URLs and SHA-256 hashes. UTC delivery times distinguish the two repeated local hours at the autumn clock change.
- Two older hourly clearing files are empty in the OMIE archive. With `ESIOS_API_KEY` available, the downloader recovers their Spanish prices from ESIOS after verifying the delivery periods and, for the hourly auction reported at quarter-hour resolution, that all four prices agree.
- [ESIOS forecast catalogue](https://www.esios.ree.es/es/previsiones-os) and [API documentation](https://api.esios.ree.es/). The backtest uses the dedicated D+1 demand, wind and photovoltaic forecast series. It assumes the scheduled publication before the day-ahead gate. The indicator response does not supply per-record forecast issue timestamps.
- [MIBGAS archive](https://www.mibgas.es/en/file-access) and [index publication timing](https://www.mibgas.es/index.php/es/cccontent/faqs). The gas feature uses the index for the previous delivery day relative to the power delivery date, to stay behind the power auction gate. The archive contains delivery dates and does not provide point-in-time revisions.

## Scope of the results

The holdout is August through October 2026. The model fits on October 2025 through May 2026 and uses June and July 2026 for calibration. The rolling variant then recalibrates using earlier cleared delivery dates. Scenario paths resample daily calibration residual ranks and apply the forecast quantiles.

The reference asset has 20 MW import and export, 40 MWh usable capacity, 95% efficiency each way, and the same 20 MWh state of charge at both ends of each delivery day. The day-ahead benchmark assumes price-taking execution and includes €5 per discharged MWh of indicative wear. Import and export charges can be supplied with `--import-cost` and `--export-cost`. The default rates are zero.

HiGHS runs the current backtest. Install the `gurobi` extra and supply a valid license to use Gurobi. The default solver selection checks Gurobi and falls back to HiGHS when unavailable.

## Day-ahead plus IDA1

The replay starts from the median-forecast day-ahead schedule. For the next day's delivery, it forecasts the IDA1 spread over the cleared day-ahead price. The 15:00 Madrid gate uses the day-ahead volume report's issue time as a proxy for when the associated prices were available. If that report was unavailable before the gate, the replay skips bidding. Lagged IDA1 spreads must pass the same issue-time check. [CNMC auction rules and schedule](https://www.boe.es/buscar/doc.php?id=BOE-A-2026-17570)

The original optimizer chooses adjustment quantities using the median spread. Both policies set buy limits €5/MWh above and sell limits €5/MWh below the resulting IDA1 forecast, rounded to cents. Simulated fills are capped at 1% of the opposite side's Spanish cleared volume, with 50% acceptance at the exact limit before applying the volume cap. Orders use 0.1 MW increments. These are configurable price-taker assumptions. Agent acceptance, local constraints, collateral, and the battery's actual bid-unit configuration require validation. [OMIE market description](https://www.omie.es/en/mercado-de-electricidad)

The offered quantities keep the cleared schedule within power and SOC limits for any partial fills. The dispatch restores the starting SOC as late as physically feasible using the cleared schedule. Positive and negative deviations are settled against historical ESIOS imbalance prices, which the dispatch policy does not see. The replay assumes the reference battery is its own balance-responsible portfolio for this calculation. [Spanish imbalance settlement rules](https://www.boe.es/buscar/doc.php?id=BOE-A-2026-17285)

The comparison applies an indicative €0.10/MWh IDA1 execution fee and the 2026 €0.04070/MWh final scheduled import charge under the direct-consumer assumption. Use `--fee` and `--final-import-fee` to match the applicable contract and delivery period. Physical import and export charges and wear come from the day-ahead run's configuration. The reference results still need asset-specific tax treatment and a check against actual settlements before commercial use. [2026 market operator remuneration order](https://boe.es/diario_boe/txt.php?id=BOE-A-2025-26705&lang=es)

Run the original and recovery-cost policies side by side with `--compare-recovery`. The recovery-cost policy estimates acceptance and cash flow from correlated IDA1 price scenarios and caps offers using the prior 31 days of auction liquidity available at the gate. It charges for terminal SOC shortfalls or surpluses in each scenario using the cleared late-day day-ahead prices, configured physical costs and adverse historical imbalance spreads. Historical imbalance prices enter this estimate only from delivery dates at least three days earlier. The ESIOS archive does not verify the publication time of each value or preserve its revisions. Realized imbalance cash flows are used to score the simulation. Operational recovery would need a tradable intraday route and applicable portfolio settlement terms.

The dashboard compares both policies against the same day-ahead schedule. August–October 2026 is the development comparison for this policy. November 1–12 is the subsequent holdout and ends on the last delivery date with complete imbalance prices at the time of the replay. The holdout keeps the original training and calibration cutoffs. To repeat the November comparison, pass auction, ESIOS and gas archives covering the original history through November 12 to both commands.

```powershell
$inputs = @('--auctions', 'data/fresh/omie_combined.csv', '--esios', 'data/fresh/esios_combined.csv', '--gas', 'data/fresh/mibgas_combined.csv')
.\.venv\Scripts\python.exe -m bess_optimizer.backtest @inputs --test-start 2026-11-01 --test-end 2026-11-12 --output runs/day_ahead_november --solver highs
.\.venv\Scripts\python.exe -m bess_optimizer.ida1 @inputs --compare-recovery --baseline runs/day_ahead_november --output runs/ida1_recovery_november --solver highs
```
