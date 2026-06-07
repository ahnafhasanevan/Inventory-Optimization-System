"""
Data Pipeline / ETL Module.

Implements:
- ETL process for Instacart data
- Scheduled forecast generation
- Automated model retraining trigger
- Error handling and logging
"""

import os
import sys
import logging
import json
from datetime import datetime, timedelta
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config.config import Config

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class DataPipeline:
    """Main ETL pipeline orchestrator."""

    def __init__(self):
        self.pipeline_log = []
        self.start_time = None
        self.end_time = None

    def log_step(self, step_name, status, message=""):
        """Log a pipeline step."""
        log_entry = {
            'timestamp': datetime.now().isoformat(),
            'step': step_name,
            'status': status,
            'message': message
        }
        self.pipeline_log.append(log_entry)
        
        if status == 'success':
            logger.info('[%s] %s', step_name, message)
        elif status == 'error':
            logger.error('[%s] %s', step_name, message)
        else:
            logger.warning('[%s] %s', step_name, message)

    def run_full_pipeline(self, sample_fraction=None, n_top_products=200):
        """Run the complete ETL pipeline from raw data to forecasts."""
        self.start_time = datetime.now()
        logger.info("=" * 60)
        logger.info("STARTING FULL DATA PIPELINE")
        logger.info("=" * 60)

        # Step 1: Data Preprocessing
        try:
            self.log_step('preprocessing', 'info', 'Starting data preprocessing')
            from src.data_preprocessing.preprocess import InstacartDataPreprocessor
            preprocessor = InstacartDataPreprocessor()
            preprocessor.run_full_pipeline(
                sample_fraction=sample_fraction,
                n_top_products=n_top_products
            )
            self.log_step('preprocessing', 'success', 'Data preprocessing complete')
        except Exception as e:
            self.log_step('preprocessing', 'error', f'Failed: {str(e)}')
            return False

        # Step 2: Feature Engineering
        try:
            self.log_step('feature_engineering', 'info', 'Starting feature engineering')
            from src.feature_engineering.features import FeatureEngineer
            fe = FeatureEngineer()
            fe.build_all_features(target_horizon=1)
            self.log_step('feature_engineering', 'success', 'Feature engineering complete')
        except Exception as e:
            self.log_step('feature_engineering', 'error', f'Failed: {str(e)}')
            return False

        # Step 3: Baseline Forecasting
        try:
            self.log_step('baseline_forecast', 'info', 'Running baseline forecasts')
            from src.models.baseline import run_baseline_for_all_products
            run_baseline_for_all_products(n_products=min(50, n_top_products))
            self.log_step('baseline_forecast', 'success', 'Baseline forecasts complete')
        except Exception as e:
            self.log_step('baseline_forecast', 'error', f'Failed: {str(e)}')
            return False

        # Step 4: Inventory Optimization
        try:
            self.log_step('optimization', 'info', 'Running inventory optimization')
            from src.optimization.optimizer import InventoryOptimizer
            optimizer = InventoryOptimizer()
            optimizer.optimize_all_products()
            optimizer.generate_recommendations()
            self.log_step('optimization', 'success', 'Inventory optimization complete')
        except Exception as e:
            self.log_step('optimization', 'error', f'Failed: {str(e)}')
            return False

        # Step 5: Scenario Simulation
        try:
            self.log_step('simulation', 'info', 'Running scenario simulations')
            from src.optimization.simulator import ScenarioSimulator
            simulator = ScenarioSimulator()
            simulator.simulate_demand_change(0.2)
            simulator.simulate_demand_change(-0.2)
            simulator.simulate_lead_time_change(5)
            self.log_step('simulation', 'success', 'Scenario simulations complete')
        except Exception as e:
            self.log_step('simulation', 'error', f'Failed: {str(e)}')
            # Simulation is non-critical, continue
        
        self.end_time = datetime.now()
        duration = (self.end_time - self.start_time).total_seconds()
        self.log_step('pipeline', 'success', f'Full pipeline completed in {duration:.1f} seconds')

        # Save pipeline log
        log_path = os.path.join(Config.LOGS_DIR, 'pipeline_log.json')
        with open(log_path, 'w') as f:
            json.dump(self.pipeline_log, f, indent=2)
        logger.info('Pipeline log saved to %s', log_path)

        return True

    def run_incremental_update(self):
        """Run incremental update (re-generate forecasts only)."""
        self.start_time = datetime.now()
        logger.info("=" * 60)
        logger.info("STARTING INCREMENTAL UPDATE")
        logger.info("=" * 60)

        # Step 1: Regenerate forecasts
        try:
            self.log_step('forecast_update', 'info', 'Regenerating forecasts')
            from src.models.baseline import run_baseline_for_all_products
            run_baseline_for_all_products(n_products=50)
            self.log_step('forecast_update', 'success', 'Forecasts regenerated')
        except Exception as e:
            self.log_step('forecast_update', 'error', f'Failed: {str(e)}')
            return False

        # Step 2: Regenerate recommendations
        try:
            self.log_step('recommendation_update', 'info', 'Regenerating recommendations')
            from src.optimization.optimizer import InventoryOptimizer
            optimizer = InventoryOptimizer()
            optimizer.load_data()
            optimizer.optimize_all_products()
            optimizer.generate_recommendations()
            self.log_step('recommendation_update', 'success', 'Recommendations regenerated')
        except Exception as e:
            self.log_step('recommendation_update', 'error', f'Failed: {str(e)}')
            return False

        self.end_time = datetime.now()
        duration = (self.end_time - self.start_time).total_seconds()
        self.log_step('incremental_update', 'success', f'Incremental update completed in {duration:.1f} seconds')

        return True

    def check_data_quality(self):
        """Run data quality checks on processed data."""
        logger.info("Running data quality checks...")
        
        checks = []
        
        # Check processed files exist
        required_files = [
            'top_products_daily_demand.csv',
            'top_products_summary.csv',
            'inventory_optimization.csv',
            'recommendations.csv',
            'baseline_results.csv'
        ]
        
        for filename in required_files:
            filepath = os.path.join(Config.DATA_PROCESSED_DIR, filename)
            if os.path.exists(filepath):
                df = pd.read_csv(filepath, nrows=5)
                checks.append({
                    'file': filename,
                    'exists': True,
                    'columns': len(df.columns),
                    'status': 'ok'
                })
            else:
                checks.append({
                    'file': filename,
                    'exists': False,
                    'columns': 0,
                    'status': 'missing'
                })
        
        # Check for empty data
        demand_path = os.path.join(Config.DATA_PROCESSED_DIR, 'top_products_daily_demand.csv')
        if os.path.exists(demand_path):
            df = pd.read_csv(demand_path)
            checks.append({
                'check': 'demand_data_non_empty',
                'status': 'ok' if len(df) > 0 else 'empty',
                'row_count': len(df)
            })
        
        quality_report = {
            'timestamp': datetime.now().isoformat(),
            'checks': checks
        }
        
        return quality_report


class ScheduledForecastGenerator:
    """Generate forecasts on a schedule."""

    def __init__(self, forecast_horizon=30):
        self.forecast_horizon = forecast_horizon

    def generate_daily_forecasts(self):
        """Generate daily forecasts for all products."""
        logger.info("Generating daily forecasts...")
        
        from src.models.baseline import BaselineForecaster
        
        demand_path = os.path.join(Config.DATA_PROCESSED_DIR, 'top_products_daily_demand.csv')
        df = pd.read_csv(demand_path, parse_dates=['date'])
        
        all_forecasts = []
        for product_id in df['product_id'].unique():
            product_data = df[df['product_id'] == product_id].copy()
            ts = product_data.set_index('date')['demand_quantity'].sort_index()
            ts = ts.asfreq('D', fill_value=0)
            
            forecaster = BaselineForecaster(window=7)
            forecast = forecaster.forecast(ts, horizon=self.forecast_horizon)
            forecast['product_id'] = product_id
            forecast['generated_at'] = datetime.now().isoformat()
            all_forecasts.append(forecast)
        
        forecasts_df = pd.concat(all_forecasts, ignore_index=True)
        
        # Save with timestamp
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_path = os.path.join(Config.DATA_PROCESSED_DIR, f'forecasts_{timestamp}.csv')
        forecasts_df.to_csv(output_path, index=False)
        
        # Also update the main forecasts file
        main_path = os.path.join(Config.DATA_PROCESSED_DIR, 'baseline_forecasts.csv')
        forecasts_df.to_csv(main_path, index=False)
        
        logger.info("Generated %d forecast records", len(forecasts_df))
        return forecasts_df


def main():
    """Main entry point for pipeline execution."""
    import argparse
    parser = argparse.ArgumentParser(description='Run data pipeline')
    parser.add_argument('--full', action='store_true', help='Run full pipeline')
    parser.add_argument('--incremental', action='store_true', help='Run incremental update')
    parser.add_argument('--quality-check', action='store_true', help='Run data quality checks')
    parser.add_argument('--sample', type=float, default=None, help='Sample fraction (e.g., 0.1)')
    parser.add_argument('--top-products', type=int, default=200, help='Number of top products')
    args = parser.parse_args()

    pipeline = DataPipeline()
    
    if args.full:
        pipeline.run_full_pipeline(sample_fraction=args.sample, n_top_products=args.top_products)
    elif args.incremental:
        pipeline.run_incremental_update()
    elif args.quality_check:
        report = pipeline.check_data_quality()
        print(json.dumps(report, indent=2))
    else:
        logger.info("Running default: incremental update")
        pipeline.run_incremental_update()


if __name__ == '__main__':
    main()
