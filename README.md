# BESS Optimizer — Multi-Market Battery Trading & Dispatch Platform

**Day-Ahead · Intraday Auctions (IDA1–3) · Continuous Intraday · aFRR Capacity & Balancing Energy · Scheduled mFRR**

BESS Optimizer helps battery owners and trading teams decide when to charge, when to sell, and how much flexibility to keep for later markets. Configure an asset, backtest a trading strategy on historical market data, and review the 15-minute dispatch schedule, cash flows and downside risk.

[Launch the dashboard](#launch-the-dashboard) · [Backtest results](#historical-backtest-results) · [Market coverage](#market-coverage) · [Operator guide](docs/owner-pilot.md)

## Historical backtest results

A historical backtest of a **20 MW / 40 MWh** battery in mainland Spain produced **€1.58 million in simulated net profit** across day-ahead and the three intraday auctions from **1 November 2025 to 31 October 2026**. All **12 months** were profitable after modeled costs. The worst day lost €7,238. In the separate **day-ahead-only** backtest, the strategy captured **89.63%** of matched perfect-foresight profit.

![Monthly net profit from the four auctions, from €54,626 in December 2025 to €223,318 in September 2026. All 12 months were positive.](docs/figures/auction-monthly-net.svg)

| Markets enabled | Delivery dates | Days | Net profit | Perfect foresight | Profit captured |
|---|---|---:|---:|---:|---:|
| Day-ahead only | 1 Nov 2025 – 31 Oct 2026 | 365 | €1,582,269 | €1,765,365 | **89.63%** |
| Day-ahead + IDA1–3 | 1 Nov 2025 – 31 Oct 2026 | 365 | **€1,583,513** | €2,452,724–2,604,429 | 60.80–64.56% |
| Four auctions + continuous intraday | 2 Mar – 1 Sep 2026 | 184 | €849,961 | €975,590–1,374,091 | 61.86–87.12% |
| Four auctions + aFRR | 18 Jul – 23 Oct 2026 | 98 | €679,886 | €884,853–1,156,372 | 58.79–76.84% |
| Four auctions + continuous intraday + aFRR | 1 Jul – 31 Aug 2026 | 62 | €367,117 | €503,104–690,491 | 53.17–72.97% |

**How to read the table.** Each benchmark gives the optimizer advance knowledge of market outcomes under matching dates, market access, battery limits, charge targets and costs. Ranges span a verified feasible schedule and the solver’s upper bound. Profit captured is strategy net divided by that benchmark. Forecast accuracy is measured separately.

The backtests use OMIE auction prices and trade records, Red Eléctrica’s ESIOS data and published reserve records. Bids, fills and battery delivery are simulated. The two aFRR rows have **41 of 98** and **24 of 62** reserve-eligible days respectively. Compare strategies on matching dates. The figures exclude capital expenditure, financing and fixed project costs.

[Monthly figures](docs/forward-cash-screen-results-monthly.csv) · [Annual results and downside](docs/pilot-performance.md) · [Market coverage and reproduction](docs/market-scope-replay.md)

### Coordinating energy and reserves

Before committing to day-ahead trades, the optimizer estimates how much power and stored energy to keep available for balancing services. It updates bids as market results arrive. In a separate backtest, this approach more than doubled aFRR cash and increased total net profit by **4.84%** against the original baseline.

The backtest covered **254 nonconsecutive delivery dates from 1 November 2025 to 21 September 2026** for a **20 MW / 40 MWh** battery in mainland Spain. It included day-ahead, IDA2, IDA3, aFRR capacity and balancing energy, and scheduled mFRR. Day-ahead results arrived in time for capacity bidding on 206 dates. [IDA1 and continuous intraday](docs/multistage-events.md) were tested separately on a 25-day subset.

| Portfolio metric | Simulated result |
|---|---:|
| Net profit after modeled costs | **€1,082,917.50** |
| Net profit gain over the original baseline | **+€50,017.55 (+4.84%)** |
| aFRR capacity payments | €134,222.08 |
| aFRR balancing energy cash | €11,507.47 |
| **Combined aFRR cash** | **€145,729.55 (+128.5%)** |
| Scheduled mFRR energy cash | €2,723.98 |
| Matched perfect-foresight net profit | €1,341,804–€1,417,462 |
| Share of perfect-foresight profit captured | **76.40–80.71%** |

The original baseline earned €1,032,899.94 in simulated net profit, including €63,771.70 in aFRR cash, on the same dates and markets. The strategies use different reserve bidding rules. The perfect-foresight range uses the coordinated strategy’s constraints.

**Risk and validation.** The strategy outperformed the baseline in 7 of 11 months. On each strategy’s weakest 26 days, daily net profit averaged €484 for the coordinated strategy and €539 for the baseline. This configuration missed its downside target and remains separate from the dashboard defaults. Independent evaluation is pending.

[Market cash and risk](docs/multistage-core.md) · [Delivery dates](docs/multistage-coverage.csv) · [Strategy and validation](docs/multistage-decision.md)

## Market coverage

| Workflow | What you can do |
|---|---|
| **Dashboard** | Run any of the five market combinations in the first table. Inspect market cash, traded MWh, daily and cumulative profit, downside, charging power and state of charge. Export schedules and cash ledgers. |
| **Continuous intraday** | Model fills using historical transactions, price limits, available volume and slippage. Public trade records cannot establish queue position or guarantee execution. |
| **aFRR** | Simulate automatic frequency restoration reserve capacity awards, mandatory balancing energy and the cost of restoring charge. |
| **Scheduled mFRR** | Use the separate [portfolio backtest](docs/multistage-core.md) for scheduled manual frequency restoration reserve. It models bid timing, ramp delivery and pending awards. This workflow requires Gurobi and archived inputs and runs outside the dashboard. |

## How the optimizer works

1. **Forecast prices.** LightGBM quantile regression estimates a range of prices for each delivery interval. The **Forecasters** tab lets you update day-ahead and intraday auction models.
2. **Generate scenarios.** Monte Carlo sampling draws on historical forecast errors to preserve relationships between prices across delivery intervals.
3. **Plan dispatch.** Model predictive control looks two days ahead, commits the first day and replans from the charge carried forward. The backtest can span any eligible date range.
4. **Control risk.** The optimizer screens day-ahead cash downside and uses conditional value at risk (CVaR) for intraday bidding. It checks power, stored energy, efficiency, wear, fees and existing commitments as decisions change.

## Launch the dashboard

1. Install [Python 3.11 or newer](https://www.python.org/downloads/) on Windows. Enable **Add Python to PATH** during setup.
2. Clone this branch or choose **Code → Download ZIP** and extract it to a writable folder.
3. In the extracted folder, double-click **[Launch Dashboard.bat](Launch%20Dashboard.bat)**. The launcher creates a virtual environment, installs dependencies and opens the dashboard in your browser. The first run needs internet access. Keep the launcher window open.
4. In **New backtest**, enter your battery capacity, charge and discharge limits, efficiencies, charge targets, wear cost, fees and taxes. Select markets and dates. Check data coverage, run the backtest and open **Profit and downside** or **Battery schedule**.

**Market data.** Bring local archives or use the dashboard’s download tools. New ESIOS downloads require a [personal API token](https://www.esios.ree.es/es/pagina/api) configured as `ESIOS_API_KEY`. Continuous intraday requires OMIE transaction ZIPs. aFRR requires balancing data and daily offer curves. The [data setup guide](docs/owner-pilot.md#data-access-for-continuous-intraday-and-afrr) covers sources and credentials.

<details>
<summary>Manual setup with PowerShell</summary>

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[analysis,afrr]"
.\.venv\Scripts\python.exe -m bess_optimizer.pilot dashboard --open-browser
```

</details>

## Operating scope

The platform prepares schedules for operator review. It does not submit market orders or control a physical battery. Live use requires validated data feeds, market access, site controls and settlement arrangements. Market calendars and settlement rules currently target mainland Spain. Other regions require local data adapters and trading rules.

[Backtesting guide](docs/replay-guide.md) · [Independent evaluation plan](docs/pilot-validation-plan.md)
