"""
Baseline Forecasting Module.
Simple moving average baseline + forecast accuracy metrics.
"""

import os
import sys
import logging
import pandas as pd
import numpy as np
from datetime import timedelta

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config.config import Config

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def calculate_metrics(actual, predicted):
    """Calculate standard forecast accuracy metrics."""
    actual = np.array(actual, dtype=float)
    predicted = np.array(predicted, dtype=float)
    mask = actual != 0
    mae = np.mean(np.abs(actual - predicted))
    rmse = np.sqrt(np.mean((actual - predicted) ** 2))
    if mask.sum() > 0:
        mape = np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100
        mpe = np.mean((actual[mask] - predicted[mask]) / actual[mask]) * 100
    else:
        mape = float('inf')
        mpe = float('inf')
    ss_res = np.sum((actual - predicted) ** 2)
    ss_tot = np.sum((actual - np.mean(actual)) ** 2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
    return {'MAE': round(mae, 4), 'RMSE': round(rmse, 4), 'MAPE': round(mape, 2), 'MPE': round(mpe, 2), 'R2': round(r2, 4)}


class BaselineForecaster:
    """Simple Moving Average baseline forecaster."""

    def __init__(self, window=7):
        self.window = window
        self.name = 'SMA_' + str(window)

    def forecast(self, series, horizon=30):
        """Generate forecast using simple moving average."""
        if len(series) < self.window:
            avg = series.mean()
        else:
            avg = series.tail(self.window).mean()
        std = series.tail(self.window).std() if len(series) >= self.window else series.std()
        if pd.isna(std):
            std = 0
        last_date = series.index[-1] if isinstance(series.index[-1], pd.Timestamp) else pd.Timestamp(series.index[-1])
        forecast_dates = [last_date + timedelta(days=i + 1) for i in range(horizon)]
        forecasts = pd.DataFrame({
            'forecast_date': forecast_dates,
            'predicted_demand': [avg] * horizon,
            'lower_bound': [max(0, avg - 1.96 * std)] * horizon,
            'upper_bound': [avg + 1.96 * std] * horizon
        })
        return forecasts

    def evaluate(self, series, test_ratio=0.2):
        """Evaluate the baseline model using time-series split."""
        split_idx = int(len(series) * (1 - test_ratio))
        train = series.iloc[:split_idx]
        test = series.iloc[split_idx:]
        if len(train) < self.window or len(test) == 0:
            return None
        predictions = []
        history = train.copy()
        for i in range(len(test)):
            pred = history.tail(self.window).mean()
            predictions.append(pred)
            history = pd.concat([history, pd.Series([test.iloc[i]], index=[test.index[i]])])
        metrics = calculate_metrics(test.values, predictions)
        return {'model': self.name, 'metrics': metrics, 'predictions': predictions,
                'actuals': test.values.tolist(), 'test_dates': test.index.tolist()}


def run_baseline_for_all_products(data_path=None, output_path=None, n_products=50):
    """Run baseline forecast for top N products and save results."""
    data_path = data_path or os.path.join(Config.DATA_PROCESSED_DIR, 'top_products_daily_demand.csv')
    output_path = output_path or os.path.join(Config.DATA_PROCESSED_DIR, 'baseline_results.csv')

    logger.info('Loading data from %s', data_path)
    df = pd.read_csv(data_path, parse_dates=['date'])
    top_products = df.groupby('product_id')['demand_quantity'].sum().nlargest(n_products).index.tolist()

    all_results = []
    forecast_results = []

    for i, product_id in enumerate(top_products):
        product_data = df[df['product_id'] == product_id].copy()
        ts = product_data.set_index('date')['demand_quantity'].sort_index()
        ts = ts.asfreq('D', fill_value=0)
        product_name = product_data['product_name'].iloc[0]

        for window in [7, 14, 30]:
            forecaster = BaselineForecaster(window=window)
            result = forecaster.evaluate(ts)
            if result:
                result_row = {'product_id': product_id, 'product_name': product_name,
                              'model': result['model'], **result['metrics']}
                all_results.append(result_row)

        forecaster = BaselineForecaster(window=7)
        fc = forecaster.forecast(ts, horizon=30)
        fc['product_id'] = product_id
        fc['product_name'] = product_name
        fc['model'] = forecaster.name
        forecast_results.append(fc)

        if (i + 1) % 10 == 0:
            logger.info('Processed %d/%d products', i + 1, len(top_products))

    results_df = pd.DataFrame(all_results)
    results_df.to_csv(output_path, index=False)
    logger.info('Baseline evaluation results saved to %s', output_path)

    forecasts_df = pd.concat(forecast_results, ignore_index=True)
    forecast_path = output_path.replace('baseline_results.csv', 'baseline_forecasts.csv')
    forecasts_df.to_csv(forecast_path, index=False)
    logger.info('Baseline forecasts saved to %s', forecast_path)

    print('\n' + '=' * 60)
    print('BASELINE FORECAST RESULTS SUMMARY')
    print('=' * 60)
    for model_name in results_df['model'].unique():
        model_data = results_df[results_df['model'] == model_name]
        avg_mae = model_data['MAE'].mean()
        avg_rmse = model_data['RMSE'].mean()
        avg_mape = model_data['MAPE'].mean()
        avg_r2 = model_data['R2'].mean()
        print(f'\n{model_name}:')
        print(f'  Avg MAE:  {avg_mae:.4f}')
        print(f'  Avg RMSE: {avg_rmse:.4f}')
        print(f'  Avg MAPE: {avg_mape:.2f}%')
        print(f'  Avg R2:   {avg_r2:.4f}')

    return results_df


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Run baseline forecasts')
    parser.add_argument('--n-products', type=int, default=50, help='Number of top products')
    args = parser.parse_args()
    run_baseline_for_all_products(n_products=args.n_products)


if __name__ == '__main__':
    main()
