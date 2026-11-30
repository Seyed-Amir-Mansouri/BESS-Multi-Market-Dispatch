"""LightGBM price quantiles and correlated price paths for the day-ahead auction."""

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd

from .auction_history import confirmed_issues, gate_times, report_times
from .fundamental_history import FUNDAMENTALS, as_of_fundamentals
from .market import MADRID, Market

QUANTILES = np.array([0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99])
FEATURES = [
    "quarter", "weekday", "year_sin", "year_cos",
    "lag_1d", "lag_2d", "lag_7d", "lag_14d", "previous_daily_mean",
    *FUNDAMENTALS, "net_demand",
]
GAS_FEATURES = ["gas_eur_mwh", "gas_change"]
ROLLING_WINDOW_DAYS = 21


def verified_day_ahead_lags(frame, decision, *, lead_days=0, lag_days=(1, 2, 7, 14)):
    gate = gate_times(frame["date"] - pd.Timedelta(days=lead_days), decision).reset_index(drop=True)
    settled = frame.loc[frame["status"].eq("cleared"), ["date", "quarter", "price_eur_mwh", "volume_report_issued_at"]].copy()
    settled["published"] = confirmed_issues(settled["volume_report_issued_at"], gate_times(settled["date"], Market.DAY_AHEAD))
    settled = settled.dropna(subset=["published", "price_eur_mwh"])
    per_period = settled.groupby(["date", "quarter"]).agg(price=("price_eur_mwh", "mean"), published=("published", "max"))
    per_day = settled.groupby("date").agg(price=("price_eur_mwh", "mean"), published=("published", "max"))

    def published_values(history, keys):
        records = history.reindex(keys).reset_index(drop=True)
        return records["price"].where(records["published"].lt(gate))

    dates = frame["date"]
    lags = {f"lag_{days}d": published_values(per_period, pd.MultiIndex.from_arrays(
        [dates - pd.Timedelta(days=days), frame["quarter"]],
    )).to_numpy() for days in lag_days}
    week = pd.concat([published_values(per_day, dates - pd.Timedelta(days=days)) for days in range(1, 8)], axis=1)
    return {**lags, "previous_daily_mean": week.iloc[:, 0].to_numpy(), "previous_week_mean": week.mean(axis=1).to_numpy()}


def feature_frame(auctions: pd.DataFrame, fundamentals: pd.DataFrame, gas: pd.DataFrame, *, as_of=None,
                  fundamental_archive=None) -> pd.DataFrame:
    frame = auctions.loc[auctions["market"].eq("DA")].copy()
    frame["delivery_utc"] = pd.to_datetime(frame["delivery_utc"], utc=True, format="mixed")
    frame = frame.sort_values("delivery_utc")
    local = frame["delivery_utc"].dt.tz_convert(MADRID)
    frame["date"] = local.dt.tz_localize(None).dt.normalize()
    frame["quarter"] = local.dt.hour * 4 + local.dt.minute // 15
    frame["weekday"] = local.dt.day_of_week
    phase = local.dt.day_of_year * (2 * np.pi / 365.25)
    frame["year_sin"], frame["year_cos"] = np.sin(phase), np.cos(phase)
    previous_day = frame["date"] - pd.Timedelta(days=1)
    if as_of is None:
        actual = frame.loc[frame["status"].eq("cleared"), ["date", "quarter", "price_eur_mwh"]]
        wall_prices = actual.groupby(["date", "quarter"])["price_eur_mwh"].mean()
        for days in (1, 2, 7, 14):
            keys = pd.MultiIndex.from_arrays([frame["date"] - pd.Timedelta(days=days), frame["quarter"]])
            frame[f"lag_{days}d"] = wall_prices.reindex(keys).to_numpy()
        daily_mean = actual.groupby("date")["price_eur_mwh"].mean()
        frame["previous_daily_mean"] = previous_day.map(daily_mean)
        frame["previous_week_mean"] = previous_day.map(daily_mean.rolling(7, min_periods=1).mean())
    else:
        frame = frame.assign(**verified_day_ahead_lags(frame, as_of))
    frame["price_anchor"] = frame["previous_daily_mean"].fillna(frame["previous_week_mean"]).fillna(0.0)

    if fundamental_archive is None:
        fundamentals = fundamentals.set_index(pd.to_datetime(fundamentals["delivery_utc"], utc=True))
        # The delivery-stamped D+1 series has hourly resolution.
        aligned = fundamentals[FUNDAMENTALS].reindex(frame["delivery_utc"].dt.floor("h"))
        frame[FUNDAMENTALS] = aligned.to_numpy()
        frame["net_demand"] = frame["demand_d1"] - frame["wind_d1"] - frame["solar_d1"]
    else:
        if as_of is None:
            raise ValueError("An auction gate is required for receipt-timestamped forecasts")
        frame = as_of_fundamentals(frame, fundamental_archive, gate_times(frame["date"], as_of))

    gas = gas.set_index(pd.to_datetime(gas["gas_delivery_date"]))["gas_eur_mwh"].sort_index()
    frame["gas_eur_mwh"] = previous_day.map(gas)
    frame["gas_change"] = frame["gas_eur_mwh"] - (previous_day - pd.Timedelta(days=1)).map(gas)
    return frame.reset_index(drop=True)


@dataclass
class Forecast:
    models: list
    features: list[str]
    offsets: np.ndarray
    residual_paths: np.ndarray
    rolling: bool
    residual_dates: pd.DatetimeIndex | None = None

    def raw_quantiles(self, frame: pd.DataFrame) -> np.ndarray:
        predicted = np.column_stack([model.predict(frame[self.features], num_threads=2) for model in self.models])
        return predicted + frame["price_anchor"].to_numpy()[:, None] if self.rolling else predicted

    def predict(self, test: pd.DataFrame, calibration: pd.DataFrame, window_days: int = ROLLING_WINDOW_DAYS,
                *, update_offsets: bool | None = None) -> np.ndarray:
        if update_offsets is None:
            update_offsets = self.rolling
        if not update_offsets:
            return np.sort(self.raw_quantiles(test) + self.offsets, axis=1)
        if "known_at" not in calibration or "known_at" not in test:
            raise ValueError("Rolling day-ahead calibration requires clearing report timestamps")
        combined = pd.concat([calibration, test], ignore_index=True)
        raw = self.raw_quantiles(combined)
        error = combined["price_eur_mwh"].to_numpy()[:, None] - raw
        result = np.empty((len(test), len(QUANTILES)))
        publication = report_times(combined["known_at"])
        for day, indices in test.groupby("date", sort=True).indices.items():
            gate = Market.DAY_AHEAD.auction_gate(day.date())
            known = (combined["date"].lt(day) & combined["date"].ge(day - pd.Timedelta(days=window_days))
                     & publication.lt(gate))
            historical_errors = error[known]
            historical_errors = historical_errors[np.isfinite(historical_errors).all(axis=1)]
            offsets = self.offsets
            if len(historical_errors) >= 10 * 92:
                recent = quantile_offsets(historical_errors)
                offsets = 0.85 * recent + 0.15 * self.offsets
            result[indices] = np.sort(raw[indices + len(calibration)] + offsets, axis=1)
        return result

    def scenarios(self, quantiles: np.ndarray, quarter: np.ndarray, count: int, seed: int) -> np.ndarray:
        if not len(self.residual_paths):
            raise ValueError("Correlated scenarios require complete calibration paths")
        generator = np.random.default_rng(seed)
        sampled = generator.choice(len(self.residual_paths), count, replace=True)
        return self.scenarios_from_indices(quantiles, quarter, sampled)

    def scenarios_from_indices(self, quantiles, quarter, indices):
        ranks = self.residual_paths[indices][:, quarter]
        # Resample whole daily rank paths, then impose the forecast marginal at every interval.
        return np.column_stack([
            np.interp(ranks[:, i], QUANTILES, quantiles[i]) for i in range(len(quarter))
        ])


def quantile_offsets(error: np.ndarray) -> np.ndarray:
    return np.array([np.quantile(error[:, i], q) for i, q in enumerate(QUANTILES)])


def fit_forecast(train: pd.DataFrame, calibration: pd.DataFrame, *, use_gas: bool, rolling: bool,
                 extra_features: tuple[str, ...] = (), scenario_quarters=range(96), min_complete_days: int = 10) -> Forecast:
    features = FEATURES + (["previous_week_mean"] if rolling else []) + (GAS_FEATURES if use_gas else [])
    features += list(extra_features)
    train = train.dropna(subset=["price_eur_mwh"])
    calibration = calibration.dropna(subset=["price_eur_mwh"]).copy()
    if train.empty or calibration.empty:
        raise ValueError("Training and calibration both require observed targets")
    models = []
    target = train["price_eur_mwh"] - train["price_anchor"] if rolling else train["price_eur_mwh"]
    for quantile in QUANTILES:
        data = lgb.Dataset(train[features], label=target)
        model = lgb.train({
            "objective": "quantile", "alpha": quantile, "verbosity": -1,
            "learning_rate": 0.045, "num_leaves": 31, "min_data_in_leaf": 60,
            "num_threads": 2, "seed": 2026, "deterministic": True, "force_col_wise": True,
        }, data, num_boost_round=220)
        models.append(model)

    forecast = Forecast(models, features, np.zeros(len(QUANTILES)), np.empty((0, 96)), rolling)
    forecast.offsets, forecast.residual_paths, forecast.residual_dates = calibrate_paths(
        forecast.raw_quantiles(calibration), calibration, scenario_quarters, min_complete_days,
    )
    return forecast


def calibrate_paths(raw, calibration, scenario_quarters=range(96), min_complete_days=10):
    """Calibrate the supplied price marginals and recover complete daily rank paths."""
    observed = calibration["price_eur_mwh"].to_numpy()
    offsets = quantile_offsets(observed[:, None] - raw)
    if min_complete_days == 0:
        return offsets, np.empty((0, 96)), None
    calibrated = np.sort(raw + offsets, axis=1)
    median = calibrated[:, 4]
    width = np.maximum(calibrated[:, 6] - calibrated[:, 2], 1.0)
    errors = calibration.assign(residual=(observed - median) / width)
    residuals = errors.pivot_table(index="date", columns="quarter", values="residual")
    residuals = residuals.reindex(columns=scenario_quarters).dropna()
    if len(residuals) < min_complete_days:
        raise ValueError("At least ten complete calibration days are required for correlated scenarios")
    ranks = ((residuals.rank(method="average") - 0.5) / len(residuals)).reindex(columns=range(96), fill_value=0.5)
    return offsets, ranks.to_numpy(), pd.DatetimeIndex(residuals.index)
