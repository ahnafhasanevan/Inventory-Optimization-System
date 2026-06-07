"""
Advanced Forecasting Models Module.

Implements 4+ forecasting models with MLflow tracking:
1. ARIMA/SARIMA
2. Prophet (by Meta)
3. XGBoost for time-series
4. Exponential Smoothing (Holt-Winters)
"""

import os
import sys
import logging
import warnings
import pandas as pd
import numpy as np
from datetime import timedelta

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config.config import Config
from src.models.baseline import calculate_metrics

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class ARIMAForecaster:
    """ARIMA/SARIMA forecaster using statsmodels."""

    def __init__(self, order=(1, 1, 1), seasonal_order=(1, 1, 1, 7)):
        self.order = order
        self.seasonal_order = seasonal_order
        self.name = 'ARIMA'
        self.model = None
        self.fitted = None

    def fit(self, series):
        """Fit ARIMA model to time-series."""
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        
        series = series.astype(float)
        try:
            self.model = SARIMAX(series, order=self.order,
                                 seasonal_order=self.seasonal_order,
                                 enforce_stationarity=False,
                                 enforce_invertibility=False)
            self.fitted = self.model.fit(disp=False, maxiter=50)
        except Exception as e:
            logger.warning('ARIMA fit failed: %s, falling back to simple ARIMA', str(e)[:100])
            try:
                self.model = SARIMAX(series, order=(1, 1, 0), enforce_stationarity=False)
                self.fitted = self.model.fit(disp=False, maxiter=50)
            except Exception:
                self.fitted = None
        return self

    def forecast(self, horizon=30):
        """Generate forecast."""
        if self.fitted is None:
            return None
        try:
            fc = self.fitted.get_forecast(steps=horizon)
            pred = fc.predicted_mean
            ci = fc.conf_int()
            return pd.DataFrame({
                'predicted_demand': pred.values,
                'lower_bound': ci.iloc[:, 0].values,
                'upper_bound': ci.iloc[:, 1].values
            })
        except Exception as e:
            logger.warning('ARIMA forecast failed: %s', str(e)[:100])
            return None

    def evaluate(self, series, test_ratio=0.2):
        """Evaluate ARIMA with time-series split."""
        split_idx = int(len(series) * (1 - test_ratio))
        train = series.iloc[:split_idx]
        test = series.iloc[split_idx:]
        
        if len(train) < 30 or len(test) == 0:
            return None
        
        try:
            self.fit(train)
            fc = self.fitted.get_forecast(steps=len(test))
            predictions = fc.predicted_mean.values
            metrics = calculate_metrics(test.values, predictions)
            return {'model': self.name, 'metrics': metrics,
                    'predictions': predictions.tolist(), 'actuals': test.values.tolist()}
        except Exception as e:
            logger.warning('ARIMA evaluate failed: %s', str(e)[:100])
            return None


class ProphetForecaster:
    """Prophet forecaster by Meta."""

    def __init__(self, seasonality_mode='multiplicative', weekly=True, yearly=True):
        self.seasonality_mode = seasonality_mode
        self.weekly = weekly
        self.yearly = yearly
        self.name = 'Prophet'
        self.model = None

    def fit(self, series):
        """Fit Prophet model."""
        from prophet import Prophet
        
        df = pd.DataFrame({
            'ds': series.index,
            'y': series.values
        })
        
        self.model = Prophet(
            seasonality_mode=self.seasonality_mode,
            weekly_seasonality=self.weekly,
            yearly_seasonality=self.yearly,
            daily_seasonality=False,
            changepoint_prior_scale=0.05
        )
        self.model.fit(df)
        return self

    def forecast(self, horizon=30):
        """Generate forecast."""
        if self.model is None:
            return None
        future = self.model.make_future_dataframe(periods=horizon)
        fc = self.model.predict(future)
        fc_tail = fc.tail(horizon)
        return pd.DataFrame({
            'predicted_demand': fc_tail['yhat'].values,
            'lower_bound': fc_tail['yhat_lower'].values,
            'upper_bound': fc_tail['yhat_upper'].values
        })

    def evaluate(self, series, test_ratio=0.2):
        """Evaluate Prophet with time-series split."""
        split_idx = int(len(series) * (1 - test_ratio))
        train = series.iloc[:split_idx]
        test = series.iloc[split_idx:]
        
        if len(train) < 30 or len(test) == 0:
            return None
        
        try:
            self.fit(train)
            future = self.model.make_future_dataframe(periods=len(test))
            fc = self.model.predict(future)
            predictions = fc.tail(len(test))['yhat'].values
            # Clip negative predictions to 0
            predictions = np.maximum(predictions, 0)
            metrics = calculate_metrics(test.values, predictions)
            return {'model': self.name, 'metrics': metrics,
                    'predictions': predictions.tolist(), 'actuals': test.values.tolist()}
        except Exception as e:
            logger.warning('Prophet evaluate failed: %s', str(e)[:100])
            return None


class XGBoostForecaster:
    """XGBoost forecaster using engineered features."""

    def __init__(self, n_estimators=200, max_depth=6, learning_rate=0.1):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.name = 'XGBoost'
        self.model = None

    def fit(self, X_train, y_train):
        """Fit XGBoost model."""
        from xgboost import XGBRegressor
        
        self.model = XGBRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            verbosity=0
        )
        self.model.fit(X_train, y_train)
        return self

    def predict(self, X):
        """Generate predictions."""
        if self.model is None:
            return None
        predictions = self.model.predict(X)
        predictions = np.maximum(predictions, 0)  # No negative demand
        return predictions

    def evaluate(self, X_train, X_test, y_train, y_test):
        """Evaluate XGBoost model."""
        try:
            self.fit(X_train, y_train)
            predictions = self.predict(X_test)
            metrics = calculate_metrics(y_test, predictions)
            return {'model': self.name, 'metrics': metrics,
                    'predictions': predictions.tolist(), 'actuals': y_test.tolist()}
        except Exception as e:
            logger.warning('XGBoost evaluate failed: %s', str(e)[:100])
            return None


class ExponentialSmoothingForecaster:
    """Exponential Smoothing (Holt-Winters) forecaster."""

    def __init__(self, trend='add', seasonal='add', seasonal_periods=7):
        self.trend = trend
        self.seasonal = seasonal
        self.seasonal_periods = seasonal_periods
        self.name = 'ExpSmoothing'
        self.model = None
        self.fitted = None

    def fit(self, series):
        """Fit Exponential Smoothing model."""
        from statsmodels.tsa.holtwinters import ExponentialSmoothing
        
        series = series.astype(float)
        try:
            self.model = ExponentialSmoothing(
                series, trend=self.trend, seasonal=self.seasonal,
                seasonal_periods=self.seasonal_periods
            )
            self.fitted = self.model.fit(optimized=True)
        except Exception:
            try:
                self.model = ExponentialSmoothing(series, trend='add', seasonal=None)
                self.fitted = self.model.fit(optimized=True)
            except Exception:
                self.fitted = None
        return self

    def forecast(self, horizon=30):
        """Generate forecast."""
        if self.fitted is None:
            return None
        try:
            fc = self.fitted.forecast(horizon)
            std_resid = self.fitted.resid.std() if hasattr(self.fitted, 'resid') else 0
            return pd.DataFrame({
                'predicted_demand': fc.values,
                'lower_bound': np.maximum(fc.values - 1.96 * std_resid, 0),
                'upper_bound': fc.values + 1.96 * std_resid
            })
        except Exception as e:
            logger.warning('ExpSmoothing forecast failed: %s', str(e)[:100])
            return None

    def evaluate(self, series, test_ratio=0.2):
        """Evaluate Exponential Smoothing."""
        split_idx = int(len(series) * (1 - test_ratio))
        train = series.iloc[:split_idx]
        test = series.iloc[split_idx:]
        
        if len(train) < 30 or len(test) == 0:
            return None
        
        try:
            self.fit(train)
            predictions = self.fitted.forecast(len(test))
            predictions = np.maximum(predictions.values, 0)
            metrics = calculate_metrics(test.values, predictions)
            return {'model': self.name, 'metrics': metrics,
                    'predictions': predictions.tolist(), 'actuals': test.values.tolist()}
        except Exception as e:
            logger.warning('ExpSmoothing evaluate failed: %s', str(e)[:100])
            return None


class ModelComparator:
    """Compare multiple forecasting models and track with MLflow."""

    def __init__(self, data_path=None, features_dir=None, use_mlflow=True):
        self.data_path = data_path or os.path.join(Config.DATA_PROCESSED_DIR, 'top_products_daily_demand.csv')
        self.features_dir = features_dir or Config.FEATURES_DIR
        self.use_mlflow = use_mlflow
        self.results = []
        self.best_models = {}

    def setup_mlflow(self):
        """Setup MLflow experiment tracking."""
        if self.use_mlflow:
            try:
                import mlflow
                mlflow.set_tracking_uri(Config.MLFLOW_TRACKING_URI)
                mlflow.set_experiment('inventory_demand_forecasting')
                logger.info('MLflow tracking configured')
            except Exception as e:
                logger.warning('MLflow setup failed: %s. Continuing without MLflow.', str(e)[:100])
                self.use_mlflow = False

    def compare_time_series_models(self, n_products=50):
        """Compare ARIMA, Prophet, and Exponential Smoothing on time-series data."""
        logger.info('Comparing time-series models on %d products', n_products)
        
        df = pd.read_csv(self.data_path, parse_dates=['date'])
        top_products = df.groupby('product_id')['demand_quantity'].sum().nlargest(n_products).index.tolist()
        
        models = [
            ARIMAForecaster(),
            ProphetForecaster(),
            ExponentialSmoothingForecaster(),
        ]
        
        for i, product_id in enumerate(top_products):
            product_data = df[df['product_id'] == product_id].copy()
            ts = product_data.set_index('date')['demand_quantity'].sort_index()
            ts = ts.asfreq('D', fill_value=0)
            product_name = product_data['product_name'].iloc[0]
            
            for model in models:
                result = model.evaluate(ts)
                if result:
                    result_row = {
                        'product_id': product_id,
                        'product_name': product_name,
                        'model': result['model'],
                        **result['metrics']
                    }
                    self.results.append(result_row)
                    
                    if self.use_mlflow:
                        self._log_to_mlflow(result_row, model)
            
            if (i + 1) % 10 == 0:
                logger.info('Processed %d/%d products', i + 1, n_products)
        
        return pd.DataFrame(self.results)

    def compare_xgboost(self, X_train, X_test, y_train, y_test, product_ids_train, product_ids_test):
        """Evaluate XGBoost with feature-engineered data."""
        logger.info('Evaluating XGBoost model')
        
        xgb = XGBoostForecaster()
        result = xgb.evaluate(X_train, X_test, y_train, y_test)
        
        if result:
            # Aggregate results per product for fair comparison
            result_row = {
                'product_id': 'aggregate',
                'product_name': 'all_products',
                'model': result['model'],
                **result['metrics']
            }
            self.results.append(result_row)
            
            if self.use_mlflow:
                self._log_to_mlflow(result_row, xgb)
        
        return result

    def _log_to_mlflow(self, result_row, model):
        """Log model results to MLflow."""
        if not self.use_mlflow:
            return
        try:
            import mlflow
            
            with mlflow.start_run(run_name=f"{result_row['model']}_{result_row['product_id']}"):
                mlflow.log_param('model_name', result_row['model'])
                mlflow.log_param('product_id', result_row['product_id'])
                
                if hasattr(model, 'order'):
                    mlflow.log_param('order', str(model.order))
                    mlflow.log_param('seasonal_order', str(model.seasonal_order))
                elif hasattr(model, 'n_estimators'):
                    mlflow.log_param('n_estimators', model.n_estimators)
                    mlflow.log_param('max_depth', model.max_depth)
                
                for metric_name in ['MAE', 'RMSE', 'MAPE', 'R2']:
                    if metric_name in result_row:
                        mlflow.log_metric(metric_name, result_row[metric_name])
        except Exception as e:
            logger.warning('MLflow logging failed: %s', str(e)[:100])

    def select_best_models(self):
        """Select best performing models based on MAPE."""
        if not self.results:
            logger.warning('No results to compare')
            return None
        
        results_df = pd.DataFrame(self.results)
        
        # Best model per product
        best = results_df.loc[results_df.groupby('product_id')['MAPE'].idxmin()]
        self.best_models = best.set_index('product_id')['model'].to_dict()
        
        # Overall model comparison
        model_comparison = results_df.groupby('model').agg({
            'MAE': 'mean', 'RMSE': 'mean', 'MAPE': 'mean', 'R2': 'mean'
        }).sort_values('MAPE')
        
        print('\n' + '=' * 60)
        print('MODEL COMPARISON RESULTS')
        print('=' * 60)
        print(model_comparison.to_string())
        print('\nBest model per product:')
        for pid, model_name in list(self.best_models.items())[:10]:
            print(f'  Product {pid}: {model_name}')
        
        # Save
        output_path = os.path.join(Config.DATA_PROCESSED_DIR, 'model_comparison.csv')
        results_df.to_csv(output_path, index=False)
        best.to_csv(output_path.replace('.csv', '_best.csv'), index=False)
        
        return results_df

    def save_forecasts(self, product_id, model, horizon=30):
        """Save model forecasts for a specific product."""
        df = pd.read_csv(self.data_path, parse_dates=['date'])
        product_data = df[df['product_id'] == product_id].copy()
        ts = product_data.set_index('date')['demand_quantity'].sort_index()
        ts = ts.asfreq('D', fill_value=0)
        
        if hasattr(model, 'fit') and hasattr(model, 'forecast'):
            try:
                model.fit(ts)
                fc = model.forecast(horizon=horizon)
                if fc is not None:
                    last_date = ts.index[-1]
                    fc['forecast_date'] = [last_date + timedelta(days=i+1) for i in range(horizon)]
                    fc['product_id'] = product_id
                    fc['model'] = model.name
                    
                    output_path = os.path.join(Config.MODELS_DIR, f'forecast_{model.name}_{product_id}.csv')
                    fc.to_csv(output_path, index=False)
                    return fc
            except Exception as e:
                logger.warning('Forecast save failed: %s', str(e)[:100])
        return None


def main():
    """Main entry point for model comparison."""
    import argparse
    parser = argparse.ArgumentParser(description='Run model comparison')
    parser.add_argument('--n-products', type=int, default=50, help='Number of top products')
    parser.add_argument('--no-mlflow', action='store_true', help='Disable MLflow tracking')
    args = parser.parse_args()

    comparator = ModelComparator(use_mlflow=not args.no_mlflow)
    comparator.setup_mlflow()
    
    # Compare time-series models
    comparator.compare_time_series_models(n_products=args.n_products)
    
    # Compare XGBoost (needs features)
    features_path = os.path.join(Config.FEATURES_DIR, 'full_features.csv')
    if os.path.exists(features_path):
        from src.feature_engineering.features import FeatureEngineer
        fe = FeatureEngineer()
        fe.load_data()
        fe.build_all_features()
        X_train, X_test, y_train, y_test, _, _ = fe.prepare_train_test_split()
        comparator.compare_xgboost(X_train, X_test, y_train, y_test, None, None)
    
    # Select best models
    results = comparator.select_best_models()
    
    logger.info('Model comparison complete!')


if __name__ == '__main__':
    main()
