import yfinance as yf
import pandas as pd

def load_stock_data(ticker="RELIANCE.NS", period="5y"):
    try:
        # Use yfinance Ticker object instead of download for better reliability
        stock = yf.Ticker(ticker)
        df = stock.history(period=period)
        
        if df.empty:
            print(f"Warning: No data returned for {ticker}")
            # Return sample data for demonstration if download fails
            return get_sample_data()
        
        df = df[['Close']]
        df.dropna(inplace=True)
        df.reset_index(inplace=True)
        return df
    except Exception as e:
        print(f"Error downloading data: {e}")
        # Return sample data for demonstration if download fails
        return get_sample_data()

def get_sample_data():
    """Generate sample data for demonstration purposes"""
    import numpy as np
    np.random.seed(42)
    dates = pd.date_range(start='2020-01-01', periods=500, freq='D')
    # Generate realistic stock-like price data with random walk
    prices = [100]
    for i in range(499):
        prices.append(prices[-1] + np.random.normal(0, 2))
    df = pd.DataFrame({'Date': dates, 'Close': prices})
    return df

def create_lag_features(df, lags=10):
    df_lag = df.copy()
    for i in range(1, lags+1):
        df_lag[f'lag_{i}'] = df_lag['Close'].shift(i)
    df_lag.dropna(inplace=True)
    return df_lag
