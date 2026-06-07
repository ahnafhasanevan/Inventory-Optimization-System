"""
Feature Engineering Pipeline for Demand Forecasting.

Creates time-series features from daily demand data:
- Lag features (1, 7, 30 days)
- Rolling statistics (mean, std, min, max)
- Seasonality indicators (day, month, quarter, week)
- Holiday/promotion flags
- Product-level features
"""

import os
import sys
import logging
import pandas as pd
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config.config import Config

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class FeatureEngineer:
    """Feature engineering pipeline for demand forecasting."""

    def __init__(self, data_path=None, output_dir=None):
        self.data_path = data_path or os.path.join(Config.DATA_PROCESSED_DIR, 'top_products_daily_demand.csv')
        self.output_dir = output_dir or Config.FEATURES_DIR
        os.makedirs(self.output_dir, exist_ok=True)
        self.data = None
        self.features = None

    def load_data(self):
        """Load the processed daily demand data."""
        logger.info('Loading data from %s', self.data_path)
        self.data = pd.read_csv(self.data_path, parse_dates=['date'])
        logger.info('Loaded %d records for %d products',
                     len(self.data), self.data['product_id'].nunique())
        return self.data

    def create_lag_features(self, df, lags=None):
        """Create lag features for each product.
        
        Args:
            df: DataFrame with product_id, date, demand_quantity
            lags: List of lag periods (days)
        """
        lags = lags or [1, 2, 3, 7, 14, 21, 30]
        logger.info('Creating lag features: %s', lags)
        
        result_frames = []
        for product_id, group in df.groupby('product_id'):
            group = group.sort_values('date').copy()
            for lag in lags:
                group[f'demand_lag_{lag}'] = group['demand_quantity'].shift(lag)
            result_frames.append(group)
        
        return pd.concat(result_frames, ignore_index=True)

    def create_rolling_features(self, df, windows=None):
        """Create rolling window statistics for each product.
        
        Args:
            df: DataFrame with product_id, date, demand_quantity
            windows: List of window sizes (days)
        """
        windows = windows or [7, 14, 30]
        logger.info('Creating rolling features: %s', windows)
        
        result_frames = []
        for product_id, group in df.groupby('product_id'):
            group = group.sort_values('date').copy()
            for w in windows:
                rolling = group['demand_quantity'].rolling(window=w, min_periods=1)
                group[f'rolling_mean_{w}'] = rolling.mean()
                group[f'rolling_std_{w}'] = rolling.std()
                group[f'rolling_min_{w}'] = rolling.min()
                group[f'rolling_max_{w}'] = rolling.max()
                group[f'rolling_median_{w}'] = rolling.median()
            result_frames.append(group)
        
        return pd.concat(result_frames, ignore_index=True)

    def create_seasonality_features(self, df):
        """Create seasonality and time-based features."""
        logger.info('Creating seasonality features')
        df = df.copy()
        
        df['day_of_week'] = df['date'].dt.dayofweek
        df['day_of_month'] = df['date'].dt.day
        df['week_of_year'] = df['date'].dt.isocalendar().week.astype(int)
        df['month'] = df['date'].dt.month
        df['quarter'] = df['date'].dt.quarter
        df['year'] = df['date'].dt.year
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        df['is_month_start'] = df['date'].dt.is_month_start.astype(int)
        df['is_month_end'] = df['date'].dt.is_month_end.astype(int)
        
        # Cyclical encoding for periodic features
        df['dow_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['dow_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
        
        return df

    def create_holiday_flags(self, df):
        """Create holiday/promotion flag features.
        
        Since the Instacart dataset uses synthetic dates, we flag
        major US holidays and typical grocery promotion periods.
        """
        logger.info('Creating holiday flags')
        df = df.copy()
        
        # Major US holidays (approximate dates in 2023-2024)
        holidays = {
            'new_year': [('01-01', '01-03')],
            'super_bowl': [('02-10', '02-12')],
            'valentines': [('02-13', '02-15')],
            'easter': [('04-07', '04-09')],
            'memorial_day': [('05-27', '05-29')],
            'independence_day': [('07-03', '07-05')],
            'labor_day': [('09-02', '09-04')],
            'thanksgiving': [('11-22', '11-25')],
            'christmas': [('12-23', '12-26')],
        }
        
        df['is_holiday'] = 0
        df['holiday_name'] = 'none'
        
        for holiday_name, date_ranges in holidays.items():
            for start_suffix, end_suffix in date_ranges:
                for year in [2023, 2024]:
                    start = pd.Timestamp(f'{year}-{start_suffix}')
                    end = pd.Timestamp(f'{year}-{end_suffix}')
                    mask = (df['date'] >= start) & (df['date'] <= end)
                    df.loc[mask, 'is_holiday'] = 1
                    df.loc[mask, 'holiday_name'] = holiday_name
        
        # Promotion periods (typical weekly grocery promotions)
        df['is_promo_weekend'] = ((df['day_of_week'] >= 4) & (df['day_of_week'] <= 6)).astype(int)
        
        return df

    def create_product_features(self, df):
        """Create product-level aggregate features."""
        logger.info('Creating product-level features')
        df = df.copy()
        
        product_stats = df.groupby('product_id').agg(
            product_avg_demand=('demand_quantity', 'mean'),
            product_std_demand=('demand_quantity', 'std'),
            product_median_demand=('demand_quantity', 'median'),
            product_max_demand=('demand_quantity', 'max'),
            product_total_demand=('demand_quantity', 'sum'),
            product_demand_days=('demand_quantity', lambda x: (x > 0).sum()),
            product_zero_days=('demand_quantity', lambda x: (x == 0).sum())
        ).reset_index()
        
        product_stats['product_demand_ratio'] = (
            product_stats['product_demand_days'] / 
            (product_stats['product_demand_days'] + product_stats['product_zero_days'])
        )
        product_stats['product_cv'] = (
            product_stats['product_std_demand'] / product_stats['product_avg_demand']
        ).fillna(0)
        
        df = df.merge(product_stats, on='product_id', how='left')
        
        return df

    def create_demand_features(self, df):
        """Create demand-specific derived features."""
        logger.info('Creating demand-derived features')
        df = df.copy()
        
        # Per product
        result_frames = []
        for product_id, group in df.groupby('product_id'):
            group = group.sort_values('date').copy()
            
            # Demand change from previous day
            group['demand_change'] = group['demand_quantity'].diff()
            group['demand_pct_change'] = group['demand_quantity'].pct_change().fillna(0).replace([np.inf, -np.inf], 0)
            
            # Exponential moving averages
            group['ema_7'] = group['demand_quantity'].ewm(span=7, adjust=False).mean()
            group['ema_30'] = group['demand_quantity'].ewm(span=30, adjust=False).mean()
            
            # Days since last non-zero demand
            nonzero_mask = group['demand_quantity'] > 0
            group['days_since_nonzero'] = 0
            last_nonzero_idx = 0
            for i in range(len(group)):
                if nonzero_mask.iloc[i]:
                    group.iloc[i, group.columns.get_loc('days_since_nonzero')] = i - last_nonzero_idx
                    last_nonzero_idx = i
                else:
                    group.iloc[i, group.columns.get_loc('days_since_nonzero')] = i - last_nonzero_idx
            
            result_frames.append(group)
        
        return pd.concat(result_frames, ignore_index=True)

    def create_target_variable(self, df, horizon=1):
        """Create target variable for supervised learning.
        
        Args:
            df: DataFrame with product_id, date, demand_quantity
            horizon: Number of days ahead to predict
        """
        logger.info('Creating target variable (horizon=%d)', horizon)
        df = df.copy()
        
        result_frames = []
        for product_id, group in df.groupby('product_id'):
            group = group.sort_values('date').copy()
            group['target_demand'] = group['demand_quantity'].shift(-horizon)
            result_frames.append(group)
        
        return pd.concat(result_frames, ignore_index=True)

    def build_all_features(self, target_horizon=1):
        """Build complete feature set."""
        logger.info('=' * 50)
        logger.info('BUILDING ALL FEATURES')
        logger.info('=' * 50)
        
        if self.data is None:
            self.load_data()
        
        df = self.data.copy()
        logger.info('Starting with %d records', len(df))
        
        df = self.create_lag_features(df)
        logger.info('After lag features: %d columns', len(df.columns))
        
        df = self.create_rolling_features(df)
        logger.info('After rolling features: %d columns', len(df.columns))
        
        df = self.create_seasonality_features(df)
        logger.info('After seasonality features: %d columns', len(df.columns))
        
        df = self.create_holiday_flags(df)
        logger.info('After holiday flags: %d columns', len(df.columns))
        
        df = self.create_product_features(df)
        logger.info('After product features: %d columns', len(df.columns))
        
        df = self.create_demand_features(df)
        logger.info('After demand features: %d columns', len(df.columns))
        
        df = self.create_target_variable(df, horizon=target_horizon)
        logger.info('After target variable: %d columns', len(df.columns))
        
        # Drop rows with NaN (from lag features)
        initial_len = len(df)
        df = df.dropna(subset=['target_demand'])
        logger.info('Dropped %d rows with NaN target', initial_len - len(df))
        
        self.features = df
        
        # Save features
        output_path = os.path.join(self.output_dir, 'full_features.csv')
        df.to_csv(output_path, index=False)
        logger.info('Features saved to %s (%d rows, %d columns)',
                     output_path, len(df), len(df.columns))
        
        return df

    def get_feature_columns(self):
        """Get list of feature column names (excluding metadata and target)."""
        if self.features is None:
            logger.error('Run build_all_features() first')
            return []
        
        exclude_cols = {'product_id', 'product_name', 'department_id', 'department',
                       'aisle_id', 'aisle', 'date', 'target_demand', 'holiday_name'}
        return [c for c in self.features.columns if c not in exclude_cols]

    def prepare_train_test_split(self, test_ratio=0.2):
        """Prepare train/test split respecting time order.
        
        Returns:
            X_train, X_test, y_train, y_test, train_df, test_df
        """
        if self.features is None:
            logger.error('Run build_all_features() first')
            return None
        
        feature_cols = self.get_feature_columns()
        df = self.features.copy()
        
        # Time-based split per product
        train_dfs, test_dfs = [], []
        for product_id, group in df.groupby('product_id'):
            group = group.sort_values('date')
            split_idx = int(len(group) * (1 - test_ratio))
            train_dfs.append(group.iloc[:split_idx])
            test_dfs.append(group.iloc[split_idx:])
        
        train_df = pd.concat(train_dfs, ignore_index=True)
        test_df = pd.concat(test_dfs, ignore_index=True)
        
        # Handle NaN in features by filling with 0
        train_df[feature_cols] = train_df[feature_cols].fillna(0)
        test_df[feature_cols] = test_df[feature_cols].fillna(0)
        # Replace inf values
        train_df[feature_cols] = train_df[feature_cols].replace([np.inf, -np.inf], 0)
        test_df[feature_cols] = test_df[feature_cols].replace([np.inf, -np.inf], 0)
        
        X_train = train_df[feature_cols].values
        X_test = test_df[feature_cols].values
        y_train = train_df['target_demand'].values
        y_test = test_df['target_demand'].values
        
        logger.info('Train: %d samples, Test: %d samples', len(X_train), len(X_test))
        
        return X_train, X_test, y_train, y_test, train_df, test_df


def main():
    """Main entry point for feature engineering."""
    fe = FeatureEngineer()
    features = fe.build_all_features(target_horizon=1)
    feature_cols = fe.get_feature_columns()
    print(f'\nTotal features: {len(feature_cols)}')
    print(f'Feature columns: {feature_cols[:20]}...')
    print(f'Total rows: {len(features)}')


if __name__ == '__main__':
    main()
