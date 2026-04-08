# Crypto Price Direction Prediction: End-to-End ML Pipeline

> Predicting BTC/USDT short-term price direction using time-series feature engineering and gradient boosting — built as a production-oriented ML pipeline.

---

## Overview

This project builds an end-to-end ML workflow for predicting BTC/USDT price direction **12 hours ahead** using historical market data from exchange APIs.

The system covers:

- Data ingestion from exchange APIs (CCXT)
- Time-series feature engineering across multiple horizons
- Threshold-based label construction for trading-oriented classification
- Model training with LightGBM and hyperparameter tuning via Optuna
- Reproducible pipeline design with strict data integrity

The objective is not to predict exact prices, but to generate reliable **directional signals** — more stable and actionable in financial settings.

---

## Problem Formulation

The task is a **multi-class classification** problem:

| Label | Class | Condition |
|-------|-------|-----------|
| 2 | Up | Return ≥ +θ |
| 0 | Down | Return ≤ −θ |
| 1 | Flat | \|Return\| < θ |

The "Flat" class filters out noise-level movements that are not actionable in trading, improving signal quality.

---

## System Pipeline

```
Market Data (BTC/USDT OHLCV)
        ↓
Data Collection (CCXT)
        ↓
Feature Engineering (22 Time-Series Indicators)
        ↓
Label Construction (Threshold-Based, θ = 1.31%)
        ↓
Train / Validation / Test Split (Time-Based, No Shuffle)
        ↓
Model Training (LightGBM + Optuna)
        ↓
Evaluation & Analysis
```

---

## Data Pipeline

- **Source**: 5 years of hourly BTC/USDT OHLCV data via CCXT
- **Scale**: ~43,781 hourly samples (~30K training samples)
- **Split**: 70% / 15% / 15% — strictly time-based, no shuffling
- **Integrity**: No future data leakage; threshold computed on training set only

---

## Feature Engineering

22 time-series features constructed across multiple lookback horizons:

| Category | Features |
|----------|----------|
| Price | Log returns, price ranges, momentum |
| Volume | Rolling averages, volume changes |
| Rolling Stats | 6h, 12h, 24h, 48h windows |

**Model input shape**: `168 hours (7-day lookback) × 22 features`

---

## Labeling Strategy

A threshold-based labeling strategy reduces noise and improves signal quality:

- **Threshold θ = 1.31%** — computed from training data only (no leakage)
- Filters out small fluctuations that are not actionable
- Aligns classification with real trading objectives

---

## Model Training & Iteration

| Version | Configuration | Validation AUC |
|---------|--------------|----------------|
| Baseline | Logistic Regression | 0.644 |
| v1 | LightGBM (50K samples) | 0.758 |
| v2 | LightGBM (200K samples) | 0.771 |
| v3 | LightGBM (larger trees) | 0.779 |
| Optuna | LightGBM + TPE tuning (30 trials) | 0.792 |
| v4 | LightGBM + extended features | 0.967 |

Hyperparameter tuning with **Optuna TPE sampler** over 30 trials with integrated experiment tracking.

---

## Evaluation

**Test set performance:**

- **Accuracy: 68.9%**
- Random baseline: 33.3%
- Naive baseline: ~60%

Key observations:
- High precision on **Flat** class → reduces unnecessary trades
- Conservative predictions reduce false positives
- Strong directional accuracy when predicting Up / Down

---

## Reproducibility

- Strict temporal train/validation/test separation
- No data leakage: threshold computed on training data only, no future data in features
- Deterministic pipeline design for consistent experiment results

---

## Tech Stack

| Category | Tools |
|----------|-------|
| ML | LightGBM, scikit-learn |
| Tuning | Optuna (TPE sampler) |
| Data | pandas, numpy |
| Collection | CCXT |
| Visualization | matplotlib, seaborn |
| Package Management | uv |

---

## Project Structure

```
├── fetch_btc_data.py       # Data collection from exchange
├── prepare_data.py         # Feature engineering and preprocessing
├── train_lightgbm.py       # Model training and evaluation
│
├── processed_data/         # Train / validation / test datasets
└── models/                 # Trained models and visualizations
```

---

## My Contribution

- Designed time-series feature engineering pipeline from scratch
- Implemented threshold-based labeling strategy for directional prediction
- Developed and iterated LightGBM models across multiple versions
- Tuned hyperparameters with Optuna and tracked experiments systematically
- Built reproducible ML workflow with strict data integrity controls

---

## Limitations

- Low recall on Up/Down classes due to conservative thresholding
- No real-time inference pipeline implemented
- Model not optimized for latency or deployment constraints

---

## Future Work

- [ ] Real-time inference pipeline
- [ ] Deep learning models (LSTM / Transformer)
- [ ] Market microstructure features (order book, funding rates)
- [ ] Backtesting framework with transaction costs
- [ ] REST API deployment
