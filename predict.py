"""Train on all of data/train-test.csv and write both submission files.

Outputs
  validation_predictions.csv          load_id,predicted_rate for the 12,000 validation loads
  data/december-chart-inputs.csv      predicted_rate column filled in (31 fixed-lane rows)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from freight_model import FreightRateModel, clean_training, daily_market_index

DATA = "data"


def city_coords(*frames: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for f in frames:
        for end in ("pickup", "delivery"):
            parts.append(f[[end, f"{end}_lat", f"{end}_lon"]].set_axis(["city", "lat", "lon"], axis=1))
    return pd.concat(parts).drop_duplicates("city").set_index("city")


def main() -> None:
    raw = pd.read_csv(f"{DATA}/train-test.csv", parse_dates=["date"])
    val = pd.read_csv(f"{DATA}/validation.csv", parse_dates=["date"])
    train, report = clean_training(raw)
    mi = daily_market_index(raw, val)

    model = FreightRateModel().fit(train, mi)
    report["corrupted_labels_trimmed"] = model.trimmed
    print("cleaning:", report)

    # 1) validation loads
    template = pd.read_csv(f"{DATA}/validation-predictions-template.csv")
    preds = pd.Series(model.predict(val), index=val["load_id"])
    template["predicted_rate"] = template["load_id"].map(preds).round(2)
    assert template["predicted_rate"].notna().all() and (template["predicted_rate"] > 0).all()
    template.to_csv("validation_predictions.csv", index=False)
    print(f"wrote validation_predictions.csv ({len(template)} rows)")

    # 2) fixed December chart: only the date changes. The file has no coordinates,
    #    market_index or quote_signal, so: coordinates come from the city table in the
    #    data, market_index is that day's market level, quote_signal is the training median.
    path = f"{DATA}/december-chart-inputs.csv"
    dec = pd.read_csv(path)
    coords = city_coords(raw, val)
    rows = dec.assign(date=pd.to_datetime(dec["date"]))
    rows["pickup_lat"] = rows["pickup"].map(coords["lat"])
    rows["pickup_lon"] = rows["pickup"].map(coords["lon"])
    rows["delivery_lat"] = rows["delivery"].map(coords["lat"])
    rows["delivery_lon"] = rows["delivery"].map(coords["lon"])
    rows["quote_signal"] = float(train["quote_signal"].median())
    dec["predicted_rate"] = np.round(model.predict(rows), 2)
    dec.to_csv(path, index=False)
    print(f"wrote {path}: ${dec.predicted_rate.min():.0f}-${dec.predicted_rate.max():.0f}")


if __name__ == "__main__":
    main()
