"""Freight rate model: a load-level gradient-boosted model plus a linear daily market model.

log(rate / distance) = lane_model(load features) + market(date)

* lane_model  - LightGBM on geography, distance, equipment, weight and quote_signal.
                No city names and no calendar features, so it works for unseen cities
                and does not try to learn dates it has never seen.
* market      - linear model on the daily mean residual: log(market_index), a time
                trend, position within the quarter, and day of week. Linear terms can
                extrapolate into Nov-Dec, where a tree model would just repeat the last
                leaf it saw.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import Ridge

ORIGIN = pd.Timestamp("2025-01-01")
EQUIPMENT = {"Dry Van": 0, "Reefer": 1, "Flatbed": 2}
LOAD_FEATURES = [
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
    "distance", "log_distance", "great_circle", "route_ratio",
    "eq", "weight", "weight_missing", "quote_signal",
]
LGB_PARAMS = dict(
    n_estimators=900, learning_rate=0.03, num_leaves=63, min_child_samples=30,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
    verbose=-1, random_state=7,
)


# ---------------------------------------------------------------- cleaning
def clean_training(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Drop labels that cannot be real market prices. Returns the kept rows and a report."""
    rpm = df["posted_rate"] / df["distance"]
    bad = ~rpm.between(0.8, 6.0)
    report = {
        "rows": len(df),
        "rate_per_mile_outliers_dropped": int(bad.sum()),
        "negative_weight": int((df["weight"] < 0).sum()),
        "missing_weight": int(df["weight"].isna().sum()),
        "missing_market_index": int(df["market_index"].isna().sum()),
    }
    return df.loc[~bad].copy(), report


def great_circle_miles(df: pd.DataFrame) -> pd.Series:
    la1, lo1, la2, lo2 = (np.radians(df[c]) for c in
                          ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"])
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * 3958.8 * np.arcsin(np.sqrt(h))


def load_features(df: pd.DataFrame, weight_median: float) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for c in ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "distance", "quote_signal"]:
        out[c] = df[c].astype(float)
    out["log_distance"] = np.log(out["distance"])
    out["great_circle"] = great_circle_miles(df)
    out["route_ratio"] = out["distance"] / out["great_circle"].clip(lower=1)
    out["eq"] = df["equipment"].map(EQUIPMENT).astype(float)
    weight = df["weight"].abs()                      # negative weights are sign errors
    out["weight_missing"] = weight.isna().astype(float)
    out["weight"] = weight.fillna(weight_median)
    return out[LOAD_FEATURES]


# ---------------------------------------------------------------- market
def daily_market_index(*frames: pd.DataFrame) -> pd.Series:
    """market_index is one value per day plus small per-load noise; average it per day."""
    allrows = pd.concat([f[["date", "market_index"]] for f in frames])
    series = allrows.groupby("date")["market_index"].mean()
    full = pd.date_range(series.index.min(), series.index.max(), freq="D")
    return series.reindex(full).interpolate().ffill().bfill()


def market_features(dates: pd.Series | pd.DatetimeIndex, mi: pd.Series) -> pd.DataFrame:
    dates = pd.DatetimeIndex(dates)
    q_start = dates.to_period("Q").start_time
    q_len = dates.to_period("Q").end_time.normalize() - q_start
    out = pd.DataFrame({
        "log_mi": np.log(mi.reindex(dates).to_numpy()),
        "trend": (dates - ORIGIN).days / 365.0,
        "quarter_progress": ((dates - q_start).days / q_len.days).to_numpy(),
    })
    for d in range(1, 7):
        out[f"dow_{d}"] = (dates.day_of_week == d).astype(float)
    return out


# ---------------------------------------------------------------- model
class FreightRateModel:
    def __init__(self, rounds: int = 3):
        self.rounds = rounds

    def fit(self, train: pd.DataFrame, mi: pd.Series, trim: float = 0.4) -> "FreightRateModel":
        """Fit, then drop rows whose label is off by more than exp(trim) (~1.5x) and refit.

        About 1.4% of posted_rate values are 0.2-0.45x or 1.7-5x the market price, spread
        evenly over dates, lanes and equipment: data-entry errors no feature can predict.
        """
        self._fit(train, mi)
        if trim:
            resid = np.log(train["posted_rate"].to_numpy() / self.predict(train))
            keep = np.abs(resid) <= trim
            self.trimmed = int((~keep).sum())
            self._fit(train.loc[keep], mi)
        return self

    def _fit(self, train: pd.DataFrame, mi: pd.Series) -> None:
        self.mi = mi
        self.weight_median = float(train["weight"].abs().median())
        X = load_features(train, self.weight_median)
        y = np.log(train["posted_rate"] / train["distance"]).to_numpy()
        dates = pd.DatetimeIndex(train["date"])
        market = np.zeros(len(train))
        # Alternate: fit lanes on y - market, then market on the daily mean residual.
        for _ in range(self.rounds):
            self.lanes = lgb.LGBMRegressor(**LGB_PARAMS).fit(X, y - market)
            resid = pd.Series(y - self.lanes.predict(X), index=dates)
            daily = resid.groupby(level=0).mean()
            counts = resid.groupby(level=0).size()
            self.market = Ridge(alpha=1e-3).fit(
                market_features(daily.index, mi), daily.to_numpy(), sample_weight=counts.to_numpy())
            market = self.market.predict(market_features(dates, mi))

    def market_effect(self, dates) -> np.ndarray:
        return self.market.predict(market_features(dates, self.mi))

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X = load_features(df, self.weight_median)
        log_rpm = self.lanes.predict(X) + self.market_effect(df["date"])
        return np.exp(log_rpm) * df["distance"].to_numpy()
