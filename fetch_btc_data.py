import ccxt
import pandas as pd
from datetime import datetime, timedelta
import time

def fetch_binance_btc_data(timeframe='1h', days=1825):
    """
    Fetch historical BTC/USDT candlestick data from Binance exchange
    
    Args:
        timeframe: Candlestick period, default '1h' (1 hour)
        days: Number of days to fetch, default 365 days (one year)
    
    Returns:
        pandas DataFrame containing OHLCV data
    """
    # Initialize Binance exchange
    exchange = ccxt.binance({
        'enableRateLimit': True,  # Enable rate limiting
        'options': {
            'defaultType': 'spot',  # Spot trading
        }
    })
    
    # Trading pair
    symbol = 'BTC/USDT'
    
    # Calculate start time (one year ago)
    end_time = datetime.now()
    start_time = end_time - timedelta(days=days)
    since = int(start_time.timestamp() * 1000)  # Convert to milliseconds timestamp
    
    print(f"Starting to fetch {symbol} {timeframe} candlestick data")
    print(f"Time range: {start_time.strftime('%Y-%m-%d %H:%M:%S')} to {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    all_ohlcv = []
    
    # Fetch data in batches (maximum 1000 records per request)
    while since < int(end_time.timestamp() * 1000):
        try:
            print(f"Fetching data, start time: {datetime.fromtimestamp(since/1000).strftime('%Y-%m-%d %H:%M:%S')}")
            
            # Fetch OHLCV data
            ohlcv = exchange.fetch_ohlcv(symbol, timeframe, since, limit=1000)
            
            if not ohlcv:
                break
                
            all_ohlcv.extend(ohlcv)
            
            # Update since timestamp to the last record's time
            since = ohlcv[-1][0] + 1
            
            print(f"Total fetched: {len(all_ohlcv)} records")
            
            # Avoid hitting rate limits
            time.sleep(exchange.rateLimit / 1000)
            
        except Exception as e:
            print(f"Error occurred: {e}")
            print("Waiting 5 seconds before retry...")
            time.sleep(5)
    
    # Convert to DataFrame
    df = pd.DataFrame(all_ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    
    # Convert timestamp to datetime
    df['datetime'] = pd.to_datetime(df['timestamp'], unit='ms')
    
    # Set datetime as index
    df.set_index('datetime', inplace=True)
    
    # Remove duplicate data
    df = df[~df.index.duplicated(keep='first')]
    
    print(f"\nData fetching completed!")
    print(f"Total records fetched: {len(df)}")
    print(f"Data time range: {df.index[0]} to {df.index[-1]}")
    print(f"\nData preview:")
    print(df.head())
    print(f"\nData statistics:")
    print(df.describe())
    
    return df

def save_data(df, filename='btc_usdt_1h.csv'):
    """
    Save data to CSV file
    """
    df.to_csv(filename)
    print(f"\nData saved to: {filename}")

if __name__ == "__main__":
    # Fetch BTC 1-hour candlestick data for the past year
    df = fetch_binance_btc_data(timeframe='1h', days=1825)
    
    # Save data
    save_data(df, 'btc_usdt_1h.csv')
    
    print("\nCompleted!")
