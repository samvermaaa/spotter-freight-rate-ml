"""Walk-forward backtest on data/train-test.csv.

The final task predicts Nov-Dec from Jan-Oct, so each fold trains on everything before a
cut-off and tests on the next two months. A second test holds out whole cities to copy
the 8 cities that appear in validation.csv but never in training.
"""
from __future__ import annotations

import json
import numpy as np
import pandas as pd
import lightgbm as lgb

from freight_model import (FreightRateModel, LGB_PARAMS, clean_training, daily_market_index,
                           load_features)

DATA = "data"
FOLDS = [("2025-05-01", "2025-07-01"), ("2025-07-01", "2025-09-01"), ("2025-09-01", "2025-11-01")]


def metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return {"MAE": float(np.mean(np.abs(p - y))),
            "MAPE_%": float(100 * np.mean(np.abs(p - y) / y)),
            "RMSE": float(np.sqrt(np.mean((p - y) ** 2))),
            "bias_%": float(100 * np.mean((p - y) / y))}


class PlainLGBM:
    """Baseline: one tree model on every column, market_index and day of week included."""

    def __init__(self, use_market_index=True):
        self.use_mi = use_market_index

    def _X(self, df):
        X = load_features(df, self.wm)
        X["dow"] = pd.DatetimeIndex(df["date"]).day_of_week
        if self.use_mi:
            X["market_index"] = df["market_index"]
        return X

    def fit(self, df, mi):
        self.wm = float(df["weight"].abs().median())
        self.m = lgb.LGBMRegressor(**LGB_PARAMS).fit(self._X(df), np.log(df.posted_rate / df.distance))
        return self

    def predict(self, df):
        return np.exp(self.m.predict(self._X(df))) * df["distance"].to_numpy()


def main():
    raw = pd.read_csv(f"{DATA}/train-test.csv", parse_dates=["date"])
    val = pd.read_csv(f"{DATA}/validation.csv", parse_dates=["date"])
    data, _ = clean_training(raw)
    mi = daily_market_index(raw, val)
    # Flag corrupted labels once with a reference model on all data, so every model is
    # trained without them and scored on the same clean rows.
    ref = FreightRateModel().fit(data, mi)
    data["corrupt"] = np.abs(np.log(data.posted_rate / ref.predict(data))) > 0.4
    print(f"corrupted labels flagged: {int(data.corrupt.sum())} of {len(data)}")
    data = data[~data.corrupt]
    models = {
        "lgbm_all_features": lambda: PlainLGBM(True),
        "lgbm_no_market_index": lambda: PlainLGBM(False),
        "lanes_plus_market (final)": lambda: FreightRateModel(),
    }
    rows = []
    for start, end in FOLDS:
        tr = data[data.date < start]
        te = data[(data.date >= start) & (data.date < end)]
        for name, make in models.items():
            p = make().fit(tr, mi).predict(te)
            rows.append({"test": f"time {start[:7]}..{end[:7]}", "model": name, **metrics(te.posted_rate, p)})

    # Unseen-city test: drop 8 cities from training, score only loads that touch them.
    rng = np.random.default_rng(0)
    cities = rng.choice(sorted(data.pickup.unique()), 8, replace=False)
    start = "2025-09-01"
    touches = data.pickup.isin(cities) | data.delivery.isin(cities)
    tr = data[(data.date < start) & ~touches]
    te = data[(data.date >= start) & touches]
    for name, make in models.items():
        p = make().fit(tr, mi).predict(te)
        rows.append({"test": "unseen cities, Sep-Oct", "model": name, **metrics(te.posted_rate, p)})

    out = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(out.round(2).to_string(index=False))
    print("\nMean over time folds:")
    print(out[out.test.str.startswith("time")].groupby("model")[["MAE", "MAPE_%", "RMSE", "bias_%"]].mean().round(2))
    out.to_csv("reports/backtest_results.csv", index=False)
    with open("reports/holdout_cities.json", "w") as f:
        json.dump(sorted(map(str, cities)), f)


if __name__ == "__main__":
    main()
