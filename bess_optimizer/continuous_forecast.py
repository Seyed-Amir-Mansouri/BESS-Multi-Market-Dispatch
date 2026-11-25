"""Calibrate prices and no-fill risk for the next continuous order window."""

from dataclasses import dataclass
from statistics import NormalDist
from zipfile import ZipFile

import lightgbm as lgb
import numpy as np
import pandas as pd

from .auction_history import confirmed_issues
from .auction_stack import AUCTIONS
from .forecast import QUANTILES, quantile_offsets
from .market import MADRID, Market, continuous_gate
from .rolling_continuous import LATENCY, STEP, archive_days, continuous_windows, read_tape, reopening_after


FEATURES = ["da_eur_mwh", "recent_eur_mwh", "recent_minus_da", "observed_width", "log_volume", "age_minutes",
            "lead", "window_minutes", "quarter", "weekday", "market_spread"]
LEADS = range(4, 16)
SCENARIOS = 32
PARAMS = {"verbosity": -1, "learning_rate": .06, "num_leaves": 15, "min_data_in_leaf": 70,
          "num_threads": 2, "deterministic": True, "force_col_wise": True, "seed": 2026}


def window_features(timeline, decision, stop, closes, anchor, estimates, volume, observed, share):
    eligible = np.flatnonzero(volume[:, 0] * share >= .1 - 1e-8)
    indices = pd.Index(eligible, name="position")
    last = pd.DatetimeIndex([observed[t] for t in indices])
    lead = ((timeline[eligible] - decision) / pd.Timedelta(minutes=15)).astype(int)
    minutes = np.minimum((closes[eligible] - decision).total_seconds(), (min(decision + STEP, stop) - decision).total_seconds()) / 60
    recent = estimates[eligible, 4]
    local = timeline[eligible].tz_convert(MADRID)
    spreads = recent - anchor[eligible]
    if ((last >= decision).any() or not np.isin(lead, LEADS).all() or (minutes <= 0).any()):
        raise ValueError("Forecast inputs must precede the decision and concern open eligible contracts")
    return pd.DataFrame({"da_eur_mwh": anchor[eligible], "recent_eur_mwh": recent, "recent_minus_da": spreads,
                         "observed_width": estimates[eligible, 6] - estimates[eligible, 2], "log_volume": np.log1p(volume[eligible, 0]),
                         "age_minutes": (decision - last).total_seconds() / 60, "lead": lead, "window_minutes": minutes,
                         "quarter": local.hour * 4 + local.minute // 15, "weekday": local.day_of_week,
                         "market_spread": float(np.median(spreads))}, index=indices)


def window_outcomes(features, tape, decision, stop, closes, share):
    active = np.zeros(len(features), dtype=bool)
    price = np.full(len(features), np.nan)
    expiries = []
    for i, t in enumerate(features.index):
        stamps, prices, mw = tape[t]
        expiry = min(decision + STEP, stop, closes[t])
        expires = expiry.value
        first, last = np.searchsorted(stamps, [(decision + LATENCY).value, expires], side="left")
        size = mw[first:last].sum()
        active[i] = size * share >= .1 - 1e-8
        if active[i]:
            price[i] = np.average(prices[first:last], weights=mw[first:last])
        expiries.append(expiry)
    return features.assign(decision=decision, expiry=expiries, active=active, price_eur_mwh=price)


def market_sessions(rows, day, timeline):
    day_ahead = rows.loc[rows["market"].eq(Market.DAY_AHEAD)].set_index("delivery_utc").reindex(timeline)
    anchor = day_ahead["price_eur_mwh"].to_numpy()
    published = confirmed_issues(day_ahead["volume_report_issued_at"], Market.DAY_AHEAD.auction_gate(day.date()))
    if not np.isfinite(anchor).all() or published.isna().any():
        return anchor, ()
    sessions = []
    last = None
    for market in AUCTIONS:
        gate = pd.Timestamp(market.intraday_gate(day.date())).tz_convert("UTC")
        if last is not None and pd.notna(last):
            sessions.append((max(last, published.max()), gate))
        market_rows = rows.loc[rows["market"].eq(market)]
        issued = confirmed_issues(market_rows["volume_report_issued_at"], gate)
        last = pd.NaT if issued.empty or issued.isna().any() else reopening_after(gate, issued.max())
    if pd.notna(last):
        sessions.append((max(last, published.max()), pd.Timestamp(continuous_gate(timeline[-1]))))
    return anchor, sessions


def collect_windows(book, auctions, share, *, first=None, last=None):
    """Keep the same order windows for learning and replay, and keep targets separate from features."""
    names = archive_days(book)
    output, benchmarks = [], []
    for day, rows in auctions.groupby("date", sort=True):
        if day not in names or (first is not None and day < first) or (last is not None and day > last):
            continue
        timeline = pd.DatetimeIndex(Market.DAY_AHEAD.periods(day.date()))
        anchor, sessions = market_sessions(rows, day, timeline)
        if not sessions:
            continue
        prior = names.get(day - pd.Timedelta(days=1))
        tape, _ = read_tape(book, names[day], timeline, prior_session=prior)
        for start, stop in sessions:
            for decision, estimates, volume, observed, closes in continuous_windows(
                    timeline, tape, start, stop, anchor, share, use_recent=True, require_reopening_prints=True):
                features = window_features(timeline, decision, stop, closes, anchor, estimates, volume, observed, share)
                outcomes = window_outcomes(features, tape, decision, stop, closes, share).assign(date=day)
                output.append(outcomes)
                benchmarks.append(estimates[features.index])
    if not output:
        raise ValueError("The trade archive contains no measured forecast windows")
    return pd.concat(output, ignore_index=True), np.vstack(benchmarks)


def expiry_cutoff(day):
    return pd.Timestamp(Market.IDA1.intraday_gate(day.date())).tz_convert("UTC")


def fit_endpoints(train, calibration, first_calibration, first_test):
    first_cut, final_cut = expiry_cutoff(first_calibration), expiry_cutoff(first_test)
    if train["date"].max() >= first_calibration or calibration["date"].max() >= first_test or first_cut >= final_cut:
        raise ValueError("Training, calibration and evaluation delivery dates must be separate and chronological")
    return train.loc[train["expiry"].le(first_cut)], calibration.loc[calibration["expiry"].le(final_cut)]


def fit_archives(training_archive, calibration_archive, auctions, share, first_test):
    dated = auctions.assign(date=auctions["delivery_utc"].dt.tz_convert(MADRID).dt.tz_localize(None).dt.normalize())
    with ZipFile(training_archive) as book:
        train, _ = collect_windows(book, dated, share)
    with ZipFile(calibration_archive) as book:
        calibration, _ = collect_windows(book, dated, share)
        first_calibration = min(archive_days(book))
    train, calibration = fit_endpoints(train, calibration, first_calibration, first_test)
    audit = {}
    for label, frame, cutoff in (("training", train, expiry_cutoff(first_calibration)),
                                 ("calibration", calibration, expiry_cutoff(first_test))):
        audit[label] = {"first": frame["date"].min().date().isoformat(), "last": frame["date"].max().date().isoformat(),
                        "windows": len(frame), "last_outcome_utc": frame["expiry"].max().isoformat(),
                        "cutoff_utc": cutoff.isoformat()}
    return fit_model(train, calibration, share), audit


def sigmoid(logits):
    return 1 / (1 + np.exp(-np.clip(logits, -50., 50.)))


def calibrate_activity(logits, actual):
    target = actual.mean()
    low, high = -40., 40.
    for _ in range(32):
        mid = (low + high) / 2
        if sigmoid(logits + mid).mean() < target:
            low = mid
        else:
            high = mid
    return (low + high) / 2


def lead_correlation(calibration, standardized_errors):
    grouped = calibration.assign(error=standardized_errors).pivot_table(index=["date", "decision"], columns="lead", values="error")
    ranks = grouped.reindex(columns=LEADS).rank()
    spearman = ranks.corr(min_periods=30).fillna(0.).to_numpy()
    raw = .8 * (2 * np.sin(np.pi * spearman / 6)) + .2 * np.eye(len(LEADS))
    np.fill_diagonal(raw, 1.)
    values, vectors = np.linalg.eigh(raw)
    cov = (vectors * np.maximum(values, 1e-4)) @ vectors.T
    sd = np.sqrt(np.diag(cov))
    return cov / np.outer(sd, sd)


@dataclass
class ContinuousPriceModel:
    regressors: list
    activity_model: lgb.Booster
    offsets: np.ndarray
    liquidity_offset: float
    correlation: np.ndarray
    share: float

    def raw_prices(self, features):
        change = np.column_stack([m.predict(features[FEATURES], num_threads=1) for m in self.regressors])
        return change + features["recent_eur_mwh"].to_numpy()[:, None]

    def predict(self, features):
        logits = self.activity_model.predict(features[FEATURES], raw_score=True, num_threads=1)
        return np.sort(self.raw_prices(features) + self.offsets, axis=1), sigmoid(logits + self.liquidity_offset)

    def predict_window(self, timeline, decision, stop, closes, anchor, estimates, volume, observed):
        features = window_features(timeline, decision, stop, closes, anchor, estimates, volume, observed, self.share)
        prices, chances = self.predict(features)
        quantiles = estimates.copy()
        quantiles[features.index] = prices
        return features, quantiles, chances

    def __call__(self, timeline, decision, stop, closes, anchor, estimates, volume, observed):
        features, quantiles, chances = self.predict_window(timeline, decision, stop, closes, anchor, estimates, volume, observed)
        indices = features.index
        paths = np.broadcast_to(anchor, (SCENARIOS, len(timeline))).copy()
        active = np.zeros_like(paths, dtype=bool)
        lead = features["lead"].to_numpy() - LEADS.start
        rng = np.random.default_rng(decision.value // pd.Timedelta(minutes=1).value)
        normals = rng.multivariate_normal(np.zeros(len(lead)), self.correlation[np.ix_(lead, lead)], size=SCENARIOS)
        cdf = NormalDist().cdf
        ranks = np.fromiter(map(cdf, normals.flat), dtype=float, count=normals.size).reshape(normals.shape)
        paths[:, indices] = np.column_stack([np.interp(ranks[:, i], QUANTILES, quantiles[t]) for i, t in enumerate(indices)])
        active[:, indices] = rng.random(ranks.shape) < chances
        return quantiles, paths, active


def fit_model(train, calibration, share):
    observed = train.loc[train["active"]]
    measured = calibration.loc[calibration["active"]]
    if min(len(observed), len(measured)) < 400 or min(train["active"].nunique(), calibration["active"].nunique()) < 2:
        raise ValueError("Both fitting periods need enough liquid and dry order windows")
    prices = lgb.Dataset(observed[FEATURES], label=observed["price_eur_mwh"] - observed["recent_eur_mwh"])
    regressors = [lgb.train({**PARAMS, "objective": "quantile", "alpha": q}, prices, num_boost_round=120)
                  for q in QUANTILES]
    activity_data = lgb.Dataset(train[FEATURES], label=train["active"].astype(int))
    activity = lgb.train({**PARAMS, "objective": "binary"}, activity_data, num_boost_round=120)
    model = ContinuousPriceModel(regressors, activity, np.zeros(len(QUANTILES)), 0., np.eye(len(LEADS)), share)
    raw = model.raw_prices(measured)
    actual = measured["price_eur_mwh"].to_numpy()
    model.offsets = quantile_offsets(actual[:, None] - raw)
    quantiles = np.sort(raw + model.offsets, axis=1)
    model.correlation = lead_correlation(measured, (actual - quantiles[:, 4]) / np.maximum(quantiles[:, 6] - quantiles[:, 2], 1.))
    logits = activity.predict(calibration[FEATURES], raw_score=True, num_threads=1)
    model.liquidity_offset = calibrate_activity(logits, calibration["active"].to_numpy())
    return model


def score_windows(test, forecasts, activity):
    liquid = test["active"].to_numpy()
    if not liquid.any():
        raise ValueError("The evaluation period needs at least one liquid window")
    error = test.loc[liquid, "price_eur_mwh"].to_numpy()[:, None] - forecasts[liquid]
    return {"median_mae_eur_mwh": float(np.abs(error[:, 4]).mean()),
            "pinball_eur_mwh": float(np.maximum(QUANTILES * error, (QUANTILES - 1) * error).mean()),
            "q10_q90_coverage": float(((error[:, 2] >= 0) & (error[:, 6] <= 0)).mean()),
            "liquidity_brier": float(np.mean(np.square(liquid - activity)))}
