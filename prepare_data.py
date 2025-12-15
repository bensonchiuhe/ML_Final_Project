import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import pickle
import os

class BTCDataPreprocessor:
    """
    Prepare BTC data for time series classification
    
    Pipeline:
    1. Load raw OHLCV data
    2. Engineer features
    3. Split by time (train/val/test)
    4. Calculate threshold θ using train data only
    5. Generate labels (Up/Down/Flat)
    6. Create sliding window sequences
    7. Normalize features using train statistics
    """
    
    def __init__(self, lookback=168, horizon=12, flat_percentile=0.60):
        """
        Args:
            lookback (int): L - number of hours to look back (default: 168 = 7 days)
            horizon (int): N - number of hours ahead to predict (default: 12 = half day)
            flat_percentile (float): percentile for determining θ threshold (default: 0.60)
        """
        self.L = lookback
        self.N = horizon
        self.flat_percentile = flat_percentile
        self.theta = None
        self.scaler = StandardScaler()
        self.feature_names = []
        
    def load_data(self, filepath):
        """Load BTC OHLCV data from CSV"""
        df = pd.read_csv(filepath, index_col='datetime', parse_dates=True)
        df = df.sort_index()
        print(f"Loaded {len(df)} records from {df.index[0]} to {df.index[-1]}")
        return df
    
    def engineer_features(self, df):
        """
        Create technical features from OHLCV data
        
        Features:
        - Returns (log)
        - Range (high-low normalized)
        - Volume changes
        - Rolling statistics (mean, std)
        """
        features = pd.DataFrame(index=df.index)
        
        # Basic price features
        features['log_return'] = np.log(df['close'] / df['close'].shift(1))
        features['log_return_open'] = np.log(df['close'] / df['open'])
        features['high_low_range'] = (df['high'] - df['low']) / df['close']
        features['close_to_high'] = (df['high'] - df['close']) / df['close']
        features['close_to_low'] = (df['close'] - df['low']) / df['close']
        
        # Volume features
        features['volume'] = df['volume']
        features['volume_change'] = df['volume'].pct_change()
        
        # Rolling statistics (24h window)
        for window in [6, 12, 24, 48]:
            features[f'return_mean_{window}h'] = features['log_return'].rolling(window).mean()
            features[f'return_std_{window}h'] = features['log_return'].rolling(window).std()
            features[f'volume_mean_{window}h'] = features['volume'].rolling(window).mean()
        
        # Price momentum
        for period in [6, 12, 24]:
            features[f'momentum_{period}h'] = np.log(df['close'] / df['close'].shift(period))
        
        # Drop NaN rows (from rolling calculations)
        features = features.dropna()
        
        # Clean infinite and extreme values
        print(f"\nCleaning features...")
        
        # Replace infinity with NaN
        features = features.replace([np.inf, -np.inf], np.nan)
        
        # Check for remaining NaN/inf
        nan_counts = features.isna().sum()
        if nan_counts.sum() > 0:
            print(f"  Found NaN values in features:")
            for col in nan_counts[nan_counts > 0].index:
                print(f"    {col}: {nan_counts[col]} NaN values")
            
            # Drop rows with NaN
            features = features.dropna()
            print(f"  Dropped rows with NaN, remaining: {len(features)} rows")
        
        # Clip extreme values (beyond 10 standard deviations)
        for col in features.columns:
            mean = features[col].mean()
            std = features[col].std()
            if std > 0:
                lower = mean - 10 * std
                upper = mean + 10 * std
                clipped = features[col].clip(lower, upper)
                n_clipped = (features[col] != clipped).sum()
                if n_clipped > 0:
                    print(f"  Clipped {n_clipped} extreme values in {col}")
                    features[col] = clipped
        
        self.feature_names = features.columns.tolist()
        print(f"\nEngineered {len(self.feature_names)} features")
        print(f"Feature names: {self.feature_names}")
        
        return features
    
    def split_by_time(self, df, train_ratio=0.70, val_ratio=0.15):
        """
        Split data by time (no shuffling!)
        
        Returns:
            train_idx, val_idx, test_idx (end indices)
        """
        T = len(df)
        train_end = int(train_ratio * T)
        val_end = int((train_ratio + val_ratio) * T)
        
        print(f"\nTime-based split:")
        print(f"  Total samples: {T}")
        print(f"  Train: [0:{train_end}] = {train_end} samples ({train_ratio*100:.0f}%)")
        print(f"  Val:   [{train_end}:{val_end}] = {val_end - train_end} samples ({val_ratio*100:.0f}%)")
        print(f"  Test:  [{val_end}:{T}] = {T - val_end} samples ({(1-train_ratio-val_ratio)*100:.0f}%)")
        
        return train_end, val_end
    
    def calculate_threshold(self, df, train_end):
        """
        Calculate θ using ONLY train data (avoid leakage!)
        
        θ = quantile(|R_t|, flat_percentile)
        where R_t = log(C_{t+N} / C_t)
        """
        # Only use train data
        train_df = df.iloc[:train_end]
        
        # Calculate N-hour forward returns
        returns = np.log(train_df['close'].shift(-self.N) / train_df['close'])
        returns = returns.dropna()
        
        # Calculate threshold from absolute returns
        self.theta = np.quantile(np.abs(returns), self.flat_percentile)
        
        # Calculate actual class distribution
        up_ratio = (returns >= self.theta).sum() / len(returns)
        down_ratio = (returns <= -self.theta).sum() / len(returns)
        flat_ratio = 1 - up_ratio - down_ratio
        
        print(f"\nThreshold calculation (using train data only):")
        print(f"  θ = {self.theta:.6f} (at {self.flat_percentile*100:.0f}th percentile)")
        print(f"  Class distribution in train:")
        print(f"    Up:   {up_ratio*100:.2f}%")
        print(f"    Down: {down_ratio*100:.2f}%")
        print(f"    Flat: {flat_ratio*100:.2f}%")
        
        return self.theta
    
    def generate_labels(self, df):
        """
        Generate labels: Up/Down/Flat based on N-hour forward return
        
        Label encoding:
            0 = Down: R_t <= -θ
            1 = Flat: |R_t| < θ
            2 = Up:   R_t >= +θ
        """
        # Calculate N-hour forward return
        forward_return = np.log(df['close'].shift(-self.N) / df['close'])
        
        # Create labels
        labels = np.ones(len(df), dtype=int)  # Default: Flat (1)
        labels[forward_return >= self.theta] = 2   # Up
        labels[forward_return <= -self.theta] = 0  # Down
        
        return labels, forward_return
    
    def create_sequences(self, features_df, labels, start_idx, end_idx):
        """
        Create sliding window sequences for a given split
        
        For each valid time t in [start_idx, end_idx):
            X[i] = features from [t-L, t-1]  (lookback window)
            y[i] = label at time t (based on t to t+N)
        
        Returns:
            X: (num_samples, L, num_features)
            y: (num_samples,)
        """
        X_list = []
        y_list = []
        valid_indices = []
        
        # We need:
        # - At least L hours of history before t
        # - At least N hours of future after t (for label)
        for t in range(start_idx, end_idx):
            # Check if we have enough history
            if t < self.L:
                continue
            
            # Check if we have enough future for label
            if t + self.N >= len(features_df):
                continue
            
            # Skip if label is NaN (shouldn't happen, but safety check)
            if np.isnan(labels[t]):
                continue
            
            # Extract sequence: [t-L, t-1]
            sequence = features_df.iloc[t - self.L:t].values
            
            # Check for NaN in sequence
            if np.isnan(sequence).any():
                continue
            
            X_list.append(sequence)
            y_list.append(labels[t])
            valid_indices.append(t)
        
        X = np.array(X_list)  # (num_samples, L, num_features)
        y = np.array(y_list)  # (num_samples,)
        
        return X, y, valid_indices
    
    def normalize_features(self, X_train, X_val, X_test):
        """
        Normalize features using ONLY train statistics
        
        Important: Fit scaler on train, transform all splits
        """
        # Reshape to 2D for scaling
        n_train, L, F = X_train.shape
        X_train_2d = X_train.reshape(-1, F)
        
        # Check for inf/nan before scaling
        print(f"\nChecking data before normalization...")
        if np.any(np.isnan(X_train_2d)):
            print(f"  WARNING: Found {np.isnan(X_train_2d).sum()} NaN values in train data")
        if np.any(np.isinf(X_train_2d)):
            print(f"  WARNING: Found {np.isinf(X_train_2d).sum()} inf values in train data")
            # Replace inf with large finite values
            X_train_2d = np.nan_to_num(X_train_2d, nan=0.0, posinf=1e10, neginf=-1e10)
            print(f"  Replaced inf values with finite numbers")
        
        # Fit scaler on train only
        self.scaler.fit(X_train_2d)
        
        # Transform all splits
        X_train_normalized = self.scaler.transform(X_train_2d).reshape(n_train, L, F)
        
        n_val = X_val.shape[0]
        X_val_2d = X_val.reshape(-1, F)
        X_val_2d = np.nan_to_num(X_val_2d, nan=0.0, posinf=1e10, neginf=-1e10)
        X_val_normalized = self.scaler.transform(X_val_2d).reshape(n_val, L, F)
        
        n_test = X_test.shape[0]
        X_test_2d = X_test.reshape(-1, F)
        X_test_2d = np.nan_to_num(X_test_2d, nan=0.0, posinf=1e10, neginf=-1e10)
        X_test_normalized = self.scaler.transform(X_test_2d).reshape(n_test, L, F)
        
        print(f"\nNormalization complete (fitted on train only)")
        print(f"  Feature means: {self.scaler.mean_[:5]}... (showing first 5)")
        print(f"  Feature stds:  {self.scaler.scale_[:5]}... (showing first 5)")
        
        return X_train_normalized, X_val_normalized, X_test_normalized
    
    def process_pipeline(self, csv_path, output_dir='processed_data'):
        """
        Complete data processing pipeline
        
        Steps:
        1. Load data
        2. Engineer features
        3. Split by time
        4. Calculate θ (train only)
        5. Generate labels
        6. Create sequences
        7. Normalize
        8. Save
        """
        print("="*80)
        print("BTC Data Processing Pipeline")
        print("="*80)
        print(f"Configuration:")
        print(f"  Lookback (L): {self.L} hours")
        print(f"  Horizon (N):  {self.N} hours")
        print(f"  Flat percentile: {self.flat_percentile}")
        print("="*80)
        
        # Step 1: Load data
        df = self.load_data(csv_path)
        
        # Step 2: Engineer features
        features_df = self.engineer_features(df)
        
        # Align df with features_df (same index)
        df = df.loc[features_df.index]
        
        # Step 3: Split by time
        train_end, val_end = self.split_by_time(features_df)
        
        # Step 4: Calculate threshold (train only!)
        self.calculate_threshold(df, train_end)
        
        # Step 5: Generate labels
        labels, forward_returns = self.generate_labels(df)
        
        # Step 6: Create sequences for each split
        print("\nCreating sequences...")
        
        X_train, y_train, train_indices = self.create_sequences(
            features_df, labels, 0, train_end
        )
        print(f"  Train: X shape {X_train.shape}, y shape {y_train.shape}")
        
        X_val, y_val, val_indices = self.create_sequences(
            features_df, labels, train_end, val_end
        )
        print(f"  Val:   X shape {X_val.shape}, y shape {y_val.shape}")
        
        X_test, y_test, test_indices = self.create_sequences(
            features_df, labels, val_end, len(features_df)
        )
        print(f"  Test:  X shape {X_test.shape}, y shape {y_test.shape}")
        
        # Print class distributions for all splits
        print("\nClass distributions:")
        for split_name, y_split in [('Train', y_train), ('Val', y_val), ('Test', y_test)]:
            counts = np.bincount(y_split, minlength=3)
            total = len(y_split)
            print(f"  {split_name:5s}: Down={counts[0]:4d} ({counts[0]/total*100:5.2f}%), "
                  f"Flat={counts[1]:4d} ({counts[1]/total*100:5.2f}%), "
                  f"Up={counts[2]:4d} ({counts[2]/total*100:5.2f}%)")
        
        # Step 7: Normalize features
        X_train, X_val, X_test = self.normalize_features(X_train, X_val, X_test)
        
        # Step 8: Save processed data
        os.makedirs(output_dir, exist_ok=True)
        
        # Save arrays
        np.save(f'{output_dir}/X_train.npy', X_train)
        np.save(f'{output_dir}/y_train.npy', y_train)
        np.save(f'{output_dir}/X_val.npy', X_val)
        np.save(f'{output_dir}/y_val.npy', y_val)
        np.save(f'{output_dir}/X_test.npy', X_test)
        np.save(f'{output_dir}/y_test.npy', y_test)
        
        # Save preprocessor (contains scaler, theta, etc.)
        with open(f'{output_dir}/preprocessor.pkl', 'wb') as f:
            pickle.dump(self, f)
        
        # Save metadata
        metadata = {
            'lookback': self.L,
            'horizon': self.N,
            'flat_percentile': self.flat_percentile,
            'theta': self.theta,
            'feature_names': self.feature_names,
            'num_features': len(self.feature_names),
            'train_samples': len(y_train),
            'val_samples': len(y_val),
            'test_samples': len(y_test),
            'train_indices': train_indices,
            'val_indices': val_indices,
            'test_indices': test_indices,
            'data_start': str(df.index[0]),
            'data_end': str(df.index[-1]),
        }
        
        with open(f'{output_dir}/metadata.pkl', 'wb') as f:
            pickle.dump(metadata, f)
        
        print(f"\n{'='*80}")
        print(f"Data saved to '{output_dir}/' directory")
        print(f"  - X_train.npy, y_train.npy")
        print(f"  - X_val.npy, y_val.npy")
        print(f"  - X_test.npy, y_test.npy")
        print(f"  - preprocessor.pkl (contains scaler)")
        print(f"  - metadata.pkl")
        print(f"{'='*80}")
        
        return {
            'X_train': X_train, 'y_train': y_train,
            'X_val': X_val, 'y_val': y_val,
            'X_test': X_test, 'y_test': y_test,
            'metadata': metadata
        }


def main():
    """
    Example usage
    """
    # Initialize preprocessor
    preprocessor = BTCDataPreprocessor(
        lookback=168,      # L = 7 days
        horizon=12,        # N = 12 hours (half day)
        flat_percentile=0.60  # 60% will be labeled as Flat
    )
    
    # Run pipeline
    data = preprocessor.process_pipeline(
        csv_path='btc_usdt_1h.csv',
        output_dir='processed_data'
    )
    
    print("\nProcessing complete! ✅")
    print("\nNext steps:")
    print("  1. Load data: X_train = np.load('processed_data/X_train.npy')")
    print("  2. Build model (LSTM/Transformer/etc.)")
    print("  3. Train with early stopping on validation set")
    print("  4. Evaluate ONCE on test set for final report")


if __name__ == "__main__":
    main()

