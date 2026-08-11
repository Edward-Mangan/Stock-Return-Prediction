# ==========================================================
# IMPORTS
# ==========================================================

import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import yfinance as yf

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score



# ==========================================
# SETTINGS
# ==========================================

START_DATE = "2018-01-01"
END_DATE = "2025-12-31"

TICKERS = [
    "AAPL","MSFT","GOOGL","AMZN","META",
    "NVDA","TSLA","JPM","V","MA",
    "UNH","HD","PG","KO","PEP",
    "BAC","XOM","CVX","JNJ","ABBV"
]

# ==========================================================
# DATA DOWNLOAD
# ==========================================================

def download_data():
    """
    Download adjusted closing prices for all selected stocks.
    """

    print("Downloading stock data...")

    # Download adjusted closing prices from Yahoo Finance.
    prices = yf.download(
        TICKERS,
        start=START_DATE,
        end=END_DATE,
        auto_adjust=True,
    )["Close"]

    print("Download complete.")

    return prices

# ==========================================================
# FEATURE ENGINEERING
# ==========================================================

def calculate_returns(prices):
    """
    Calculate daily percentage returns for all stocks.
    """

    # Convert prices into daily percentage returns.
    returns = prices.pct_change()

    # Remove the first row created by pct_change().
    returns = returns.dropna()

    return returns


def create_features(prices, returns, ticker):
    """
    Create lagged return, volatility and trend features for one stock.
    """

    features = pd.DataFrame(index=returns.index)

    # Lagged return features
    features["return_1d"] = returns[ticker].shift(1)

    features["return_5d"] = prices[ticker].pct_change(5).shift(1)

    features["return_20d"] = prices[ticker].pct_change(20).shift(1)

    # Rolling volatility features
    features["volatility_5d"] = (
        returns[ticker]
        .rolling(5)
        .std()
        .shift(1)
    )

    features["volatility_20d"] = (
        returns[ticker]
        .rolling(20)
        .std()
        .shift(1)
    )
    features["return_60d"] = prices[ticker].pct_change(60).shift(1)

    features["volatility_60d"] = (
        returns[ticker]
        .rolling(60)
        .std()
        .shift(1)
    )

    # Moving average features
    features["ma_10"] = (
        prices[ticker]
        .rolling(10)
        .mean()
        .shift(1)
    )

    features["ma_50"] = (
        prices[ticker]
        .rolling(50)
        .mean()
        .shift(1)
    )
    
    # Price relative to long-term trend
    features["price_vs_ma50"] = (
            prices[ticker].shift(1)
            / features["ma_50"]
            - 1
    )

    return features



def create_target(returns, ticker):
    """
    Tomorrow's return for one stock.
    """

    return returns[ticker].shift(-1)


# ============================================================
# MODEL TRAINING AND EVALUATION
# ============================================================

def train_models(dataset):
    """
    Train multiple machine learning models and compare performance.
    """
    # Separate features and target variable.
    X = dataset.drop(columns=["target", "ticker"])
    y = dataset["target"]

    # Use historical data for training and 2024 onwards for testing.
    X_train = X.loc[:'2023-12-31']
    X_test = X.loc['2024-01-01':]

    y_train = y.loc[:'2023-12-31']
    y_test = y.loc['2024-01-01':]

    # Machine learning models to compare.
    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Random Forest": RandomForestRegressor(
            n_estimators=30,
            random_state=42,
            n_jobs=-1
        )
    }

    print("\nModel Comparison")
    print("-" * 45)

    results_summary = []

    # Train and evaluate each model.
    for name, model in models.items():

        # Train the model.
        model.fit(X_train, y_train)

        # Generate predictions on the test set.
        predictions = model.predict(X_test)

        # Store actual and predicted returns.
        results = pd.DataFrame({
            "Actual": y_test,
            "Predicted": predictions
        })

        results = results.sort_index()

        # Plot actual vs predicted returns.
        plt.figure(figsize=(12, 6))

        plt.plot(results.index[:100],
                 results["Actual"][:100],
                 label="Actual")

        plt.plot(results.index[:100],
                 results["Predicted"][:100],
                 label="Predicted")

        plt.title(f"{name}: Actual vs Predicted Returns")
        plt.xlabel("Date")
        plt.ylabel("Return")
        plt.legend()

        plt.tight_layout()
        plt.savefig(f"../figures/{name}.png")
        plt.close()

        # Calculate evaluation metrics.
        mse = mean_squared_error(y_test, predictions)
        r2 = r2_score(y_test, predictions)

        # Save model performance.
        results_summary.append({
            "Model": name,
            "MSE": mse,
            "R2": r2
        })

        print(f"{name:<20} MSE: {mse:.6f}   R²: {r2:.4f}")

    # Save model comparison results.
    results_df = pd.DataFrame(results_summary)

    results_df.to_csv("../data/model_results.csv", index=False)

    print("\nResults saved to data/model_results.csv")


# ============================================================
# MAIN PROGRAM
# ============================================================

if __name__ == "__main__":

    # Download historical stock prices.
    prices = download_data()

    # Calculate daily returns.
    returns = calculate_returns(prices)

    datasets = []

    # Build a dataset for each stock.
    for ticker in TICKERS:

        features = create_features(prices, returns, ticker)

        target = create_target(returns, ticker)

        dataset = features.copy()

        dataset["target"] = target

        dataset["ticker"] = ticker

        dataset = dataset.dropna()

        datasets.append(dataset)

    # Combine all stocks into one dataset.
    dataset = pd.concat(datasets)

    # Sort observations by date.
    dataset = dataset.sort_index()

    # Train and evaluate the machine learning models.
    train_models(dataset)






























