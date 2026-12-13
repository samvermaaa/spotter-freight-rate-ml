# Freight Rate Prediction (Spotter ML Engineer assessment)

Predicts `posted_rate` for 12,000 loads dated Nov-Dec 2025 from labelled loads dated Jan-Oct 2025.

## Model in one paragraph

`log(rate / distance) = lane price + market level`. The lane price is a LightGBM model on
pickup/delivery coordinates, distance, great-circle miles, equipment, weight and `quote_signal`
(no city names, so it handles the 8 cities that appear only in validation). The market level is a
linear model on the daily average `market_index`, a time trend, position within the quarter and
day of week, fitted to the daily mean residual. The two parts are fitted alternately. Linear market
terms extrapolate into Nov-Dec; a tree on raw `market_index` does not (it under-prices by ~3%).

## Validation

Walk-forward folds with a two-month horizon (the shape of the real task), plus a test that holds
out 8 whole cities. Mean of the three time folds:

| Model | MAE ($) | MAPE (%) | Bias (%) |
|---|---|---|---|
| LightGBM, all columns | 67.5 | 2.88 | -1.88 |
| LightGBM, no market_index | 57.7 | 2.44 | -1.04 |
| **Lanes + market (final)** | **51.5** | **2.20** | **-0.90** |

Full table: `reports/backtest_results.csv`. Write-up: `reports/Sam_Verma_Freight_Rate_Report.pdf`.

## Data cleaning

- 536 rows with rate per mile outside $0.80-$6.00 dropped; 141 more dropped after a first fit for
  being over ~1.5x off (about 1.4% of labels are 0.2-0.45x or 1.7-5x the market price at random).
- Negative weights are sign errors (mirror of the positive range): absolute value taken.
- Missing weight: training median plus a missing flag. Missing `market_index`: the daily average is used.

## Run

Put the assessment files in `data/` with the names they were sent under:
`train-test.csv`, `validation.csv`, `validation-predictions-template.csv`, `december-chart-inputs.csv`.

```bash
python -m venv .venv && . .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python backtest.py      # walk-forward + unseen-city validation -> reports/backtest_results.csv
python predict.py       # -> validation_predictions.csv and fills data/december-chart-inputs.csv
python score.py --predictions validation_predictions.csv --december-predictions data/december-chart-inputs.csv
```

`score.py` is the provided scorer, unchanged; it writes `scorer_results/candidate_december.png`.
The report is built with `node reports/make_report.js .` (needs `npm install docx`).

## Files

- `freight_model.py` - features, cleaning, and the two-part model
- `backtest.py` - validation and baselines
- `predict.py` - final training and both prediction files
- `validation_predictions.csv` - submission (`load_id,predicted_rate`)
