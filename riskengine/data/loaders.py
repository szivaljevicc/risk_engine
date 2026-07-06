"""Data loading utilities for pulling and preparing market data."""
import numpy as np
import pandas as pd
import yfinance as yf


def download_returns(ticker: str, start: str, end: str) -> pd.Series:
    """
    Download daily close prices for a ticker and return daily log returns (%).

    Parameters
    ----------
    ticker : str
        Yahoo Finance ticker symbol (e.g. "^FCHI" for CAC 40).
    start, end : str
        Date strings, e.g. "2010-01-01".

    Returns
    -------
    pd.Series
        Daily log returns in percent, indexed by date.
    """
    data = yf.download(ticker, start=start, end=end)
    prices = data["Close"][ticker]
    returns = 100 * np.log(prices / prices.shift(1))
    return returns.dropna()