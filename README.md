# Stock Return Prediction using Machine Learning

## Overview

This project builds a machine learning pipeline to predict next-day stock returns using historical market data.

Historical adjusted closing prices for 20 large-cap US equities are downloaded from Yahoo Finance. Predictive features are engineered from historical returns, volatility and price trends before training multiple regression models to forecast the following day's return.

The project compares the performance of Linear Regression, Ridge Regression and Random Forest models using a chronological train-test split.

---

## Dataset

- **Source:** Yahoo Finance (via `yfinance`)
- **Period:** January 2018 – December 2025
- **Stocks:** 20 US large-cap companies

Example tickers include:

- Apple (AAPL)
- Microsoft (MSFT)
- Amazon (AMZN)
- Nvidia (NVDA)
- JPMorgan (JPM)
- Johnson & Johnson (JNJ)

---

## Feature Engineering

The following predictive features are created for every stock:

### Return Features

- Previous 1-day return
- Previous 5-day return
- Previous 20-day return
- Previous 60-day return

### Volatility Features

- 5-day rolling volatility
- 20-day rolling volatility
- 60-day rolling volatility

### Trend Features

- 10-day moving average
- 50-day moving average
- Price relative to the 50-day moving average

The prediction target is the **next trading day's return**.

---

## Machine Learning Models

Three regression models are trained and compared:

- Linear Regression
- Ridge Regression
- Random Forest Regressor

---

## Model Evaluation

Training data:

- January 2018 – December 2023

Testing data:

- January 2024 onwards

Performance is evaluated using:

- Mean Squared Error (MSE)
- R² Score

Prediction plots are automatically generated for each model.

---

## Project Structure

```
02-Stock-Return-Prediction/
│
├── data/
│   └── model_results.csv
│
├── figures/
│   ├── Linear Regression.png
│   ├── Ridge Regression.png
│   └── Random Forest.png
│
├── src/
│   └── return_prediction.py
│
├── README.md
└── requirements.txt
```

---

## Libraries Used

- pandas
- numpy
- matplotlib
- yfinance
- scikit-learn

---

## Results

Three machine learning models were trained on historical equity data (2018–2023) and evaluated on a time-based holdout test set (2024–2025).

| Model | Summary |
|-------|---------|
| Linear Regression | Achieved the best out-of-sample performance. |
| Ridge Regression | Produced similar results to Linear Regression. |
| Random Forest | Underperformed the linear models on this dataset. |

Model performance metrics (Mean Squared Error and R²) are saved in:

```text
data/model_results.csv
```

Prediction graphs comparing actual and predicted next-day returns are saved in:

```text
figures/
```

## Future Improvements

- Experiment with additional technical indicators as predictive features.
- Tune model parameters to improve performance.
- Compare a wider range of regression models.
- Train on a larger universe of stocks and a longer historical period.
- Investigate different prediction horizons (weekly and monthly returns).

## Author

Developed as a machine learning portfolio project using Python and scikit-learn.