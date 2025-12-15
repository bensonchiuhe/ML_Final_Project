# ML_Final_Project

## Binance BTC Data Fetcher

This project uses CCXT library to fetch historical BTC/USDT candlestick data from Binance exchange.

### Prerequisites

This project uses [uv](https://github.com/astral-sh/uv) as the package manager. Install uv first if you haven't:

```bash
# On macOS and Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# On Windows
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### Installation

Install dependencies using uv:

```bash
uv sync
```

Or install globally:

```bash
uv pip install -e .
```

### Usage

Run the script to fetch BTC 1-hour candlestick data for the past year:

```bash
uv run fetch_btc_data.py
```

Or if you've installed it globally:

```bash
python fetch_btc_data.py
```

### Output

The script generates a `btc_usdt_1h.csv` file containing the following fields:
- timestamp: Timestamp (milliseconds)
- open: Opening price
- high: Highest price
- low: Lowest price
- close: Closing price
- volume: Trading volume
- datetime: Date and time (as index)

### Customization

You can modify the parameters in the script to adjust the data fetching:

```python
# Change timeframe (e.g., '1m', '5m', '15m', '1h', '4h', '1d')
df = fetch_binance_btc_data(timeframe='1h', days=365)

# Change number of days
df = fetch_binance_btc_data(timeframe='1h', days=180)  # Fetch 180 days of data
```

### Features

- ✅ Automatic batch fetching (avoids API limits)
- ✅ Rate limit protection
- ✅ Error handling and automatic retry
- ✅ Duplicate removal
- ✅ Data statistics and preview
- ✅ Easy to customize timeframe and duration

---

## Data Preprocessing for ML

After fetching the data, use `prepare_data.py` to process it for machine learning:

### What it does:

1. **Feature Engineering**: Creates technical indicators (returns, volatility, momentum, etc.)
2. **Time-based Split**: Splits data chronologically (70% train / 15% val / 15% test)
3. **Label Generation**: Creates Up/Down/Flat labels based on N-hour forward returns
4. **Sliding Window**: Generates sequences with L hours of lookback
5. **Normalization**: Standardizes features using train statistics only (no data leakage!)

### Usage:

```bash
# First, install scikit-learn if needed
uv sync

# Run preprocessing
uv run prepare_data.py
```

### Configuration:

You can adjust hyperparameters in `prepare_data.py`:

```python
preprocessor = BTCDataPreprocessor(
    lookback=168,       # L = 7 days of hourly data
    horizon=12,         # N = predict 12 hours ahead
    flat_percentile=0.60  # 60% of samples labeled as "Flat"
)
```

### Output:

Creates `processed_data/` directory with:
- `X_train.npy`, `y_train.npy` - Training sequences and labels
- `X_val.npy`, `y_val.npy` - Validation data
- `X_test.npy`, `y_test.npy` - Test data
- `preprocessor.pkl` - Fitted scaler for inference
- `metadata.pkl` - Configuration and statistics

### Label Definition:

- **Up (2)**: Forward return ≥ +θ (strong upward movement)
- **Down (0)**: Forward return ≤ -θ (strong downward movement)  
- **Flat (1)**: |Forward return| < θ (sideways/noise)

Where θ is calculated from train data to avoid leakage.
