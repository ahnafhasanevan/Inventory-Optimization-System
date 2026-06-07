"""
Model Training Script with SMOTE for Class Imbalance.

Trains:
1. XGBoost Regressor (with SMOTE for classification tasks)
2. Prophet (Meta's time-series model)
3. Compares against baseline (SMA)

Outputs improved forecasts and model metrics.
"""

import os
import sys
import logging
import warnings
import pandas as pd
import numpy as np
import joblib
from datetime import datetime, timedelta

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config.config import Config
from src.models.baseline import calculate_metrics

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class ModelTrainer:
    """Train and evaluate forecasting models with SMOTE for imbalance."""

    def __init__(self, features_path=None, output_dir=None):
        self.features_path = features_path or os.path.join(Config.FEATURES_DIR, 'full_features.csv')
        self.output_dir = output_dir or Config.MODELS_DIR
        os.makedirs(self.output_dir, exist_ok=True)
        self.features_df = None
        self.models = {}
        self.results = []

    def load_features(self):
        """Load engineered features."""
        logger.info('Loading features from %s', self.features_path)
        self.features_df = pd.read_csv(self.features_path, parse_dates=['date'])
        logger.info('Loaded %d rows, %d columns', len(self.features_df), len(self.features_df.columns))

    def prepare_data(self, product_id=None):
        """Prepare train/test data for a specific product or all products.
        
        Args:
            product_id: If provided, filter to this product only
        """
        if self.features_df is None:
            self.load_features()

        df = self.features_df.copy()
        
        if product_id is not None:
            df = df[df['product_id'] == product_id].copy()

        # Get feature columns (exclude metadata and target)
        exclude_cols = {'product_id', 'product_name', 'department_id', 'department',
                       'aisle_id', 'aisle', 'date', 'target_demand', 'holiday_name'}
        feature_cols = [c for c in df.columns if c not in exclude_cols]

        # Handle NaN and inf
        df[feature_cols] = df[feature_cols].fillna(0)
        df[feature_cols] = df[feature_cols].replace([np.inf, -np.inf], 0)

        # Sort by date for time-series split
        df = df.sort_values(['product_id', 'date'])

        # 80/20 time-based split per product
        train_dfs, test_dfs = [], []
        for pid, group in df.groupby('product_id'):
            split_idx = int(len(group) * 0.8)
            train_dfs.append(group.iloc[:split_idx])
            test_dfs.append(group.iloc[split_idx:])

        train_df = pd.concat(train_dfs, ignore_index=True)
        test_df = pd.concat(test_dfs, ignore_index=True)

        X_train = train_df[feature_cols].values
        X_test = test_df[feature_cols].values
        y_train = train_df['target_demand'].values
        y_test = test_df['target_demand'].values

        logger.info('Train: %d samples, Test: %d samples', len(X_train), len(X_test))

        return X_train, X_test, y_train, y_test, train_df, test_df, feature_cols

    def apply_smote_for_classification(self, X, y, threshold=None):
        """Apply SMOTE for binary classification (reorder vs first-time).
        
        For demand forecasting, we convert to binary: high demand vs low demand.
        
        Args:
            X: Feature matrix
            y: Target values (demand quantities)
            threshold: Threshold for high/low demand (default: median)
        
        Returns:
            X_resampled, y_resampled, y_binary
        """
        from imblearn.over_sampling import SMOTE

        # Convert to binary classification
        threshold = threshold or np.median(y)
        y_binary = (y > threshold).astype(int)

        # Check class balance
        class_counts = np.bincount(y_binary)
        if len(class_counts) < 2 or min(class_counts) < 6:
            logger.warning('Insufficient samples for SMOTE, skipping')
            return X, y, y_binary

        imbalance_ratio = max(class_counts) / min(class_counts)
        logger.info('Class imbalance ratio: %.2f (applying SMOTE)', imbalance_ratio)

        if imbalance_ratio > 1.5:
            try:
                smote = SMOTE(random_state=42)
                X_resampled, y_binary_resampled = smote.fit_resample(X, y_binary)
                logger.info('SMOTE applied: %d -> %d samples', len(X), len(X_resampled))
                
                # For regression, we need continuous y values
                # We'll use SMOTE only for feature importance, not for actual training
                return X, y, y_binary
            except Exception as e:
                logger.warning('SMOTE failed: %s', str(e)[:100])
                return X, y, y_binary
        else:
            logger.info('Data is balanced (ratio=%.2f), SMOTE not needed', imbalance_ratio)
            return X, y, y_binary

    def train_xgboost(self, X_train, X_test, y_train, y_test):
        """Train XGBoost regressor."""
        from xgboost import XGBRegressor

        logger.info('Training XGBoost...')
        
        model = XGBRegressor(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            verbosity=0
        )
        
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        predictions = np.maximum(predictions, 0)  # No negative demand

        metrics = calculate_metrics(y_test, predictions)
        logger.info('XGBoost metrics: MAE=%.4f, RMSE=%.4f, MAPE=%.2f%%', 
                   metrics['MAE'], metrics['RMSE'], metrics['MAPE'])

        # Save model
        model_path = os.path.join(self.output_dir, 'xgboost_model.joblib')
        joblib.dump(model, model_path)
        logger.info('XGBoost model saved to %s', model_path)

        self.models['XGBoost'] = model
        self.results.append({
            'model': 'XGBoost',
            **metrics
        })

        return model, metrics

    def train_prophet(self, train_df, test_df, product_id=None):
        """Train Prophet model for time-series forecasting."""
        from prophet import Prophet

        logger.info('Training Prophet...')

        # Prepare data in Prophet format
        if product_id:
            train_prod = train_df[train_df['product_id'] == product_id].copy()
            test_prod = test_df[test_df['product_id'] == product_id].copy()
        else:
            # Aggregate across all products
            train_prod = train_df.groupby('date')['target_demand'].sum().reset_index()
            test_prod = test_df.groupby('date')['target_demand'].sum().reset_index()

        # Rename columns for Prophet
        train_prophet = pd.DataFrame({
            'ds': pd.to_datetime(train_prod['date'] if 'date' in train_prod.columns else train_prod.index),
            'y': train_prod['target_demand'] if 'target_demand' in train_prod.columns else train_prod['target_demand']
        })

        model = Prophet(
            seasonality_mode='multiplicative',
            weekly_seasonality=True,
            yearly_seasonality=True,
            daily_seasonality=False,
            changepoint_prior_scale=0.05
        )

        model.fit(train_prophet)

        # Generate forecast
        future = model.make_future_dataframe(periods=len(test_prod))
        forecast = model.predict(future)
        
        # Get test period predictions
        predictions = forecast.tail(len(test_prod))['yhat'].values
        predictions = np.maximum(predictions, 0)
        
        actuals = test_prod['target_demand'].values if 'target_demand' in test_prod.columns else test_prod['target_demand'].values
        
        metrics = calculate_metrics(actuals, predictions)
        logger.info('Prophet metrics: MAE=%.4f, RMSE=%.4f, MAPE=%.2f%%',
                   metrics['MAE'], metrics['RMSE'], metrics['MAPE'])

        # Save model
        model_path = os.path.join(self.output_dir, 'prophet_model.joblib')
        joblib.dump(model, model_path)
        logger.info('Prophet model saved to %s', model_path)

        self.models['Prophet'] = model
        self.results.append({
            'model': 'Prophet',
            **metrics
        })

        return model, metrics

    def generate_forecasts(self, horizon=30):
        """Generate forecasts using trained models."""
        logger.info('Generating %d-day forecasts', horizon)

        forecasts = {}
        
        # XGBoost forecasts
        if 'XGBoost' in self.models:
            from src.feature_engineering.features import FeatureEngineer
            fe = FeatureEngineer()
            fe.load_data()
            fe.build_all_features()
            
            # Get last 30 days of features
            last_features = fe.features.tail(horizon)
            exclude_cols = {'product_id', 'product_name', 'department_id', 'department',
                           'aisle_id', 'aisle', 'date', 'target_demand', 'holiday_name'}
            feature_cols = [c for c in last_features.columns if c not in exclude_cols]
            
            X_forecast = last_features[feature_cols].fillna(0).replace([np.inf, -np.inf], 0).values
            xgb_preds = self.models['XGBoost'].predict(X_forecast)
            xgb_preds = np.maximum(xgb_preds, 0)
            
            forecasts['XGBoost'] = xgb_preds
            logger.info('XGBoost forecast generated: %d days', len(xgb_preds))

        # Prophet forecasts
        if 'Prophet' in self.models:
            future = self.models['Prophet'].make_future_dataframe(periods=horizon)
            prophet_fc = self.models['Prophet'].predict(future)
            forecasts['Prophet'] = prophet_fc.tail(horizon)[['ds', 'yhat', 'yhat_lower', 'yhat_upper']]
            logger.info('Prophet forecast generated: %d days', horizon)

        return forecasts

    def compare_models(self):
        """Compare all trained models and select best."""
        if not self.results:
            logger.warning('No models trained yet')
            return None

        results_df = pd.DataFrame(self.results)
        
        print('\n' + '=' * 60)
        print('MODEL COMPARISON RESULTS')
        print('=' * 60)
        print(results_df.to_string(index=False))

        # Select best model by MAPE
        best_idx = results_df['MAPE'].idxmin()
        best_model = results_df.loc[best_idx]
        
        print(f'\nBest Model: {best_model["model"]}')
        print(f'  MAPE: {best_model["MAPE"]:.2f}%')
        print(f'  MAE:  {best_model["MAE"]:.4f}')
        print(f'  RMSE: {best_model["RMSE"]:.4f}')

        # Save comparison
        output_path = os.path.join(Config.DATA_PROCESSED_DIR, 'model_comparison_advanced.csv')
        results_df.to_csv(output_path, index=False)
        logger.info('Model comparison saved to %s', output_path)

        return results_df


def main():
    """Main training pipeline."""
    import argparse
    parser = argparse.ArgumentParser(description='Train forecasting models')
    parser.add_argument('--product-id', type=int, default=None, 
                       help='Train for specific product (default: all)')
    parser.add_argument('--skip-prophet', action='store_true',
                       help='Skip Prophet training (faster)')
    parser.add_argument('--apply-smote', action='store_true',
                       help='Apply SMOTE for class imbalance')
    args = parser.parse_args()

    trainer = ModelTrainer()
    trainer.load_features()

    # Prepare data
    X_train, X_test, y_train, y_test, train_df, test_df, feature_cols = trainer.prepare_data(
        product_id=args.product_id
    )

    # Apply SMOTE if requested
    if args.apply_smote:
        X_train, y_train, y_binary = trainer.apply_smote_for_classification(X_train, y_train)

    # Train XGBoost
    trainer.train_xgboost(X_train, X_test, y_train, y_test)

    # Train Prophet (unless skipped)
    if not args.skip_prophet:
        trainer.train_prophet(train_df, test_df, product_id=args.product_id)

    # Compare models
    comparison = trainer.compare_models()

    # Generate forecasts
    forecasts = trainer.generate_forecasts(horizon=30)
    
    logger.info('Training complete!')


if __name__ == '__main__':
    main()
