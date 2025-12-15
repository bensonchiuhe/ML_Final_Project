import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.metrics import precision_recall_fscore_support
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import json
import os
from tqdm import tqdm

class LightGBMTrainer:
    """
    Train LightGBM model for BTC price movement prediction
    
    Task: Predict Up/Down/Flat based on past 168 hours of features
    """
    
    def __init__(self, output_dir='models'):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.model = None
        self.best_iteration = None
        
    def load_data(self, data_dir='processed_data'):
        """
        Load preprocessed data
        
        Original shape: (samples, 168, 22)
        We need to reshape for LightGBM: (samples, 168*22)
        """
        print("Loading data...")
        
        X_train = np.load(f'{data_dir}/X_train.npy')
        y_train = np.load(f'{data_dir}/y_train.npy')
        X_val = np.load(f'{data_dir}/X_val.npy')
        y_val = np.load(f'{data_dir}/y_val.npy')
        X_test = np.load(f'{data_dir}/X_test.npy')
        y_test = np.load(f'{data_dir}/y_test.npy')
        
        print(f"Original shapes:")
        print(f"  X_train: {X_train.shape}, y_train: {y_train.shape}")
        print(f"  X_val:   {X_val.shape}, y_val:   {y_val.shape}")
        print(f"  X_test:  {X_test.shape}, y_test:  {y_test.shape}")
        
        # Reshape 3D → 2D for LightGBM
        # (samples, 168, 22) → (samples, 168*22)
        X_train_flat = X_train.reshape(X_train.shape[0], -1)
        X_val_flat = X_val.reshape(X_val.shape[0], -1)
        X_test_flat = X_test.reshape(X_test.shape[0], -1)
        
        print(f"\nReshaped for LightGBM:")
        print(f"  X_train: {X_train_flat.shape}")
        print(f"  X_val:   {X_val_flat.shape}")
        print(f"  X_test:  {X_test_flat.shape}")
        
        return {
            'X_train': X_train_flat,
            'y_train': y_train,
            'X_val': X_val_flat,
            'y_val': y_val,
            'X_test': X_test_flat,
            'y_test': y_test
        }
    
    def create_lgb_datasets(self, data):
        """
        Create LightGBM Dataset objects
        """
        train_data = lgb.Dataset(
            data['X_train'], 
            label=data['y_train'],
            free_raw_data=False
        )
        
        val_data = lgb.Dataset(
            data['X_val'], 
            label=data['y_val'],
            reference=train_data,
            free_raw_data=False
        )
        
        return train_data, val_data
    
    def train(self, data, params=None):
        """
        Train LightGBM model with early stopping
        
        Args:
            data: dict with X_train, y_train, X_val, y_val
            params: LightGBM parameters (optional)
        """
        print("\n" + "="*80)
        print("Training LightGBM Model")
        print("="*80)
        
        # Default parameters
        if params is None:
            params = {
                'objective': 'multiclass',
                'num_class': 3,
                'metric': 'multi_logloss',
                'boosting_type': 'gbdt',
                'num_leaves': 31,
                'learning_rate': 0.05,
                'feature_fraction': 0.8,
                'bagging_fraction': 0.8,
                'bagging_freq': 5,
                'max_depth': -1,
                'min_data_in_leaf': 20,
                'verbose': -1,
                'force_col_wise': True,
            }
        
        print("\nModel Parameters:")
        for key, value in params.items():
            print(f"  {key}: {value}")
        
        # Create datasets
        train_data, val_data = self.create_lgb_datasets(data)
        
        # Calculate class weights for imbalanced data
        class_counts = np.bincount(data['y_train'])
        total = len(data['y_train'])
        class_weights = {i: total / (len(class_counts) * count) 
                        for i, count in enumerate(class_counts)}
        
        print(f"\nClass distribution in training:")
        for i, count in enumerate(class_counts):
            print(f"  Class {i}: {count} ({count/total*100:.2f}%) - weight: {class_weights[i]:.3f}")
        
        # Add class weights to sample weights
        sample_weights = np.array([class_weights[y] for y in data['y_train']])
        train_data.set_weight(sample_weights)
        
        # Train with early stopping and progress bar
        print("\nTraining...")
        
        # Custom callback for tqdm progress bar
        class TqdmCallback:
            def __init__(self, total_rounds):
                self.pbar = tqdm(total=total_rounds, desc="Training", unit="iter")
                self.current_iter = 0
                
            def __call__(self, env):
                self.current_iter = env.iteration
                self.pbar.update(1)
                self.pbar.set_postfix({
                    'train_loss': f"{env.evaluation_result_list[0][2]:.4f}",
                    'val_loss': f"{env.evaluation_result_list[1][2]:.4f}"
                })
                
            def close(self):
                self.pbar.close()
        
        tqdm_callback = TqdmCallback(total_rounds=1000)
        
        callbacks = [
            lgb.early_stopping(stopping_rounds=50, verbose=False),
            lgb.log_evaluation(period=0),  # Disable default logging
            tqdm_callback
        ]
        
        self.model = lgb.train(
            params,
            train_data,
            num_boost_round=1000,
            valid_sets=[train_data, val_data],
            valid_names=['train', 'val'],
            callbacks=callbacks
        )
        
        tqdm_callback.close()
        
        self.best_iteration = self.model.best_iteration
        print(f"\nBest iteration: {self.best_iteration}")
        print(f"Best validation loss: {self.model.best_score['val']['multi_logloss']:.6f}")
        
        return self.model
    
    def evaluate(self, data, dataset_name='val'):
        """
        Evaluate model on a dataset
        """
        X = data[f'X_{dataset_name}']
        y_true = data[f'y_{dataset_name}']
        
        # Predict
        y_pred_proba = self.model.predict(X, num_iteration=self.best_iteration)
        y_pred = np.argmax(y_pred_proba, axis=1)
        
        # Calculate metrics
        accuracy = accuracy_score(y_true, y_pred)
        
        print(f"\n{'='*80}")
        print(f"{dataset_name.upper()} Set Evaluation")
        print(f"{'='*80}")
        print(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        
        # Detailed classification report
        print("\nClassification Report:")
        print(classification_report(
            y_true, y_pred,
            target_names=['Down (0)', 'Flat (1)', 'Up (2)'],
            digits=4
        ))
        
        # Per-class metrics
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true, y_pred, average=None
        )
        
        print("\nPer-class Metrics:")
        class_names = ['Down', 'Flat', 'Up']
        for i, name in enumerate(class_names):
            print(f"  {name:5s}: Precision={precision[i]:.4f}, "
                  f"Recall={recall[i]:.4f}, F1={f1[i]:.4f}, Support={support[i]}")
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'support': support,
            'confusion_matrix': cm,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba
        }
    
    def plot_confusion_matrix(self, cm, dataset_name='Validation'):
        """
        Plot confusion matrix heatmap
        """
        plt.figure(figsize=(10, 8))
        
        # Normalize confusion matrix
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        # Plot
        sns.heatmap(
            cm_normalized,
            annot=True,
            fmt='.2%',
            cmap='Blues',
            xticklabels=['Down (0)', 'Flat (1)', 'Up (2)'],
            yticklabels=['Down (0)', 'Flat (1)', 'Up (2)'],
            cbar_kws={'label': 'Percentage'}
        )
        
        plt.title(f'Confusion Matrix - {dataset_name} Set\n(Normalized by True Label)', 
                  fontsize=14, pad=20)
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.tight_layout()
        
        # Save
        filename = f'{self.output_dir}/confusion_matrix_{dataset_name.lower()}.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved to: {filename}")
        plt.close()
    
    def plot_feature_importance(self, top_n=30):
        """
        Plot feature importance
        """
        importance = self.model.feature_importance(importance_type='gain')
        feature_names = [f'feature_{i}' for i in range(len(importance))]
        
        # Create dataframe and sort
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        # Plot top N features
        plt.figure(figsize=(12, 10))
        top_features = importance_df.head(top_n)
        
        plt.barh(range(len(top_features)), top_features['importance'])
        plt.yticks(range(len(top_features)), top_features['feature'])
        plt.xlabel('Importance (Gain)', fontsize=12)
        plt.ylabel('Feature', fontsize=12)
        plt.title(f'Top {top_n} Feature Importance', fontsize=14, pad=20)
        plt.gca().invert_yaxis()
        plt.tight_layout()
        
        # Save
        filename = f'{self.output_dir}/feature_importance.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"Feature importance plot saved to: {filename}")
        plt.close()
        
        return importance_df
    
    def save_model(self):
        """
        Save trained model
        """
        model_path = f'{self.output_dir}/lightgbm_model.txt'
        self.model.save_model(model_path)
        print(f"\nModel saved to: {model_path}")
        
        # Save metadata
        metadata = {
            'best_iteration': self.best_iteration,
            'best_score': self.model.best_score,
            'num_features': self.model.num_feature(),
        }
        
        metadata_path = f'{self.output_dir}/model_metadata.json'
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        print(f"Metadata saved to: {metadata_path}")
    
    def full_pipeline(self):
        """
        Complete training pipeline
        """
        print("="*80)
        print("LightGBM Training Pipeline for BTC Price Prediction")
        print("="*80)
        
        # Load data
        data = self.load_data()
        
        # Train model
        self.train(data)
        
        # Evaluate on validation set
        val_results = self.evaluate(data, 'val')
        self.plot_confusion_matrix(val_results['confusion_matrix'], 'Validation')
        
        # Evaluate on test set (final evaluation - only once!)
        test_results = self.evaluate(data, 'test')
        self.plot_confusion_matrix(test_results['confusion_matrix'], 'Test')
        
        # Feature importance
        importance_df = self.plot_feature_importance(top_n=30)
        importance_df.to_csv(f'{self.output_dir}/feature_importance.csv', index=False)
        
        # Save model
        self.save_model()
        
        print("\n" + "="*80)
        print("Training Complete! ✅")
        print("="*80)
        print(f"\nSummary:")
        print(f"  Validation Accuracy: {val_results['accuracy']:.4f}")
        print(f"  Test Accuracy:       {test_results['accuracy']:.4f}")
        print(f"\nFiles saved in '{self.output_dir}/' directory:")
        print(f"  - lightgbm_model.txt (trained model)")
        print(f"  - model_metadata.json")
        print(f"  - confusion_matrix_validation.png")
        print(f"  - confusion_matrix_test.png")
        print(f"  - feature_importance.png")
        print(f"  - feature_importance.csv")
        print("="*80)
        
        return {
            'model': self.model,
            'val_results': val_results,
            'test_results': test_results,
            'importance': importance_df
        }


def main():
    """
    Run LightGBM training
    """
    trainer = LightGBMTrainer(output_dir='models')
    results = trainer.full_pipeline()
    
    print("\n" + "="*80)
    print("Next Steps:")
    print("="*80)
    print("1. Check confusion matrices to understand prediction patterns")
    print("2. Look at feature importance to see which time periods matter most")
    print("3. If validation accuracy is much higher than test:")
    print("   → Try reducing model complexity (fewer num_leaves, higher min_data_in_leaf)")
    print("4. If both accuracies are similar but low:")
    print("   → Try feature engineering or different horizons")
    print("5. To use the model for prediction:")
    print("   → Load with: model = lgb.Booster(model_file='models/lightgbm_model.txt')")
    print("="*80)


if __name__ == "__main__":
    main()

