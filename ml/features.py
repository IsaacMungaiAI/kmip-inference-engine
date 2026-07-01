"""Feature engineering for ML models.

Fetches historical stock prices, financial metrics, and dividend data
from the database and computes feature vectors used for training and prediction.

Source tables (managed by Drizzle):
  - stock_prices
  - financial_metrics
  - dividends

Feature examples:
  - Price moving averages (7, 30, 90 day)
  - Price volatility
  - Revenue growth rate
  - Profit margin
  - Debt-to-equity ratio
  - Dividend yield
  - ROE, ROA
"""

import numpy as np
import pandas as pd

from database import get_pool


async def build_features(company_id: str) -> pd.DataFrame:
    pool = await get_pool()
    async with pool.acquire() as conn:
        prices = await conn.fetch(
            "SELECT date, close FROM stock_prices WHERE company_id = $1 ORDER BY date",
            company_id,
        )
        metrics = await conn.fetch(
            "SELECT * FROM financial_metrics WHERE company_id = $1 ORDER BY period_end",
            company_id,
        )
        divs = await conn.fetch(
            "SELECT ex_date, amount FROM dividends WHERE company_id = $1 ORDER BY ex_date",
            company_id,
        )

    if not prices:
        return pd.DataFrame()

    df_prices = pd.DataFrame(prices, columns=["date", "close"]).set_index("date")
    df_prices.index = pd.to_datetime(df_prices.index)
    df_close = df_prices["close"].astype(float)

    features = pd.DataFrame(index=df_close.index)

    features["price_ma_7"] = df_close.rolling(7).mean()
    features["price_ma_30"] = df_close.rolling(30).mean()
    features["price_ma_90"] = df_close.rolling(90).mean()
    features["price_std_30"] = df_close.rolling(30).std()
    features["daily_return"] = df_close.pct_change()
    features["volatility_30"] = features["daily_return"].rolling(30).std()
    features["high_low_ratio"] = df_close.rolling(30).max() / df_close.rolling(30).min()
    features["close"] = df_close

    if metrics:
        df_metrics = pd.DataFrame(metrics)
        for col in ["revenue", "net_income", "total_assets", "total_liabilities", "equity"]:
            if col in df_metrics.columns:
                df_metrics[col] = df_metrics[col].astype(float)

        if "revenue" in df_metrics.columns and "net_income" in df_metrics.columns:
            df_metrics["profit_margin"] = df_metrics["net_income"] / df_metrics["revenue"].replace(0, np.nan)
        if "total_liabilities" in df_metrics.columns and "equity" in df_metrics.columns:
            df_metrics["debt_to_equity"] = df_metrics["total_liabilities"] / df_metrics["equity"].replace(0, np.nan)
        if "net_income" in df_metrics.columns and "equity" in df_metrics.columns:
            df_metrics["roe"] = df_metrics["net_income"] / df_metrics["equity"].replace(0, np.nan)
        if "net_income" in df_metrics.columns and "total_assets" in df_metrics.columns:
            df_metrics["roa"] = df_metrics["net_income"] / df_metrics["total_assets"].replace(0, np.nan)

        if "period_end" in df_metrics.columns:
            df_metrics["period_end"] = pd.to_datetime(df_metrics["period_end"])
            df_metrics = df_metrics.set_index("period_end")
            metric_cols = [c for c in df_metrics.columns if c != "company_id" and c != "id"]
            for col in metric_cols:
                features[col] = df_metrics[col].reindex(features.index, method="ffill")

    if divs:
        df_divs = pd.DataFrame(divs)
        df_divs["ex_date"] = pd.to_datetime(df_divs["ex_date"])
        df_divs["amount"] = df_divs["amount"].astype(float)
        df_divs = df_divs.set_index("ex_date")
        features["dividend_yield"] = (df_divs["amount"] * 4) / features["close"]
        features["dividend_amount"] = df_divs["amount"].reindex(features.index, method="ffill")

    return features.dropna()


async def build_latest_features(company_id: str) -> pd.DataFrame:
    full = await build_features(company_id)
    if full.empty:
        return full
    return full.iloc[[-1]]
