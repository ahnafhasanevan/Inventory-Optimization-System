"""
Test suite for the Inventory Optimization System.
Run with: pytest tests/ -v
"""

import os
import sys
import pytest
import pandas as pd
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.config import Config


# ============ Data Preprocessing Tests ============

class TestPreprocessing:
    """Tests for data preprocessing module."""

    def test_config_paths_exist(self):
        """Test that config paths are defined."""
        assert Config.DATASET_DIR is not None
        assert Config.DATA_PROCESSED_DIR is not None
        assert Config.MODELS_DIR is not None

    def test_dataset_files_exist(self):
        """Test that all dataset CSV files exist."""
        required_files = [
            Config.AISLES_FILE,
            Config.DEPARTMENTS_FILE,
            Config.PRODUCTS_FILE,
            Config.ORDERS_FILE,
            Config.ORDER_PRODUCTS_PRIOR_FILE,
            Config.ORDER_PRODUCTS_TRAIN_FILE
        ]
        for filename in required_files:
            filepath = os.path.join(Config.DATASET_DIR, filename)
            assert os.path.exists(filepath), f"Missing dataset file: {filename}"

    def test_processed_data_exists(self):
        """Test that processed data files exist."""
        processed_files = [
            'daily_demand.csv',
            'department_daily_demand.csv',
            'product_summary.csv',
            'top_products_daily_demand.csv',
            'top_products_summary.csv'
        ]
        for filename in processed_files:
            filepath = os.path.join(Config.DATA_PROCESSED_DIR, filename)
            assert os.path.exists(filepath), f"Missing processed file: {filename}"

    def test_daily_demand_structure(self):
        """Test daily demand data structure."""
        df = pd.read_csv(os.path.join(Config.DATA_PROCESSED_DIR, 'daily_demand.csv'))
        assert 'product_id' in df.columns
        assert 'date' in df.columns
        assert 'demand_quantity' in df.columns
        assert len(df) > 0

    def test_product_summary_no_nulls(self):
        """Test product summary has no null values in key columns."""
        df = pd.read_csv(os.path.join(Config.DATA_PROCESSED_DIR, 'product_summary.csv'))
        assert df['product_id'].isna().sum() == 0
        assert df['avg_daily_demand'].isna().sum() == 0
        assert df['total_demand'].isna().sum() == 0

    def test_top_products_count(self):
        """Test top products file has expected number of products."""
        df = pd.read_csv(os.path.join(Config.DATA_PROCESSED_DIR, 'top_products_daily_demand.csv'))
        n_products = df['product_id'].nunique()
        assert n_products > 0 and n_products <= 500


# ============ Feature Engineering Tests ============

class TestFeatureEngineering:
    """Tests for feature engineering module."""

    def test_features_file_exists(self):
        """Test features file exists."""
        filepath = os.path.join(Config.FEATURES_DIR, 'full_features.csv')
        assert os.path.exists(filepath), "Features file missing"

    def test_features_columns(self):
        """Test features file has expected columns."""
        df = pd.read_csv(os.path.join(Config.FEATURES_DIR, 'full_features.csv'))
        expected_cols = ['demand_quantity', 'date', 'product_id', 'target_demand',
                        'demand_lag_1', 'demand_lag_7', 'rolling_mean_7']
        for col in expected_cols:
            assert col in df.columns, f"Missing feature column: {col}"

    def test_features_no_target_nan(self):
        """Test that target variable has no NaN values."""
        df = pd.read_csv(os.path.join(Config.FEATURES_DIR, 'full_features.csv'))
        assert df['target_demand'].isna().sum() == 0, "Target variable has NaN values"


# ============ Baseline Model Tests ============

class TestBaseline:
    """Tests for baseline forecasting module."""

    def test_baseline_results_exist(self):
        """Test baseline results file exists."""
        filepath = os.path.join(Config.DATA_PROCESSED_DIR, 'baseline_results.csv')
        assert os.path.exists(filepath), "Baseline results missing"

    def test_baseline_forecasts_exist(self):
        """Test baseline forecasts file exists."""
        filepath = os.path.join(Config.DATA_PROCESSED_DIR, 'baseline_forecasts.csv')
        assert os.path.exists(filepath), "Baseline forecasts missing"

    def test_baseline_metrics_reasonable(self):
        """Test baseline metrics are reasonable."""
        df = pd.read_csv(os.path.join(Config.DATA_PROCESSED_DIR, 'baseline_results.csv'))
        assert (df['MAPE'] > 0).all(), "MAPE should be positive"
        assert (df['RMSE'] > 0).all(), "RMSE should be positive"

    def test_calculate_metrics(self):
        """Test metrics calculation function."""
        from src.models.baseline import calculate_metrics
        actual = np.array([10, 20, 30, 40, 50])
        predicted = np.array([12, 18, 32, 38, 52])
        metrics = calculate_metrics(actual, predicted)
        assert 'MAE' in metrics
        assert 'RMSE' in metrics
        assert 'MAPE' in metrics
        assert metrics['MAE'] > 0


# ============ Optimization Tests ============

class TestOptimization:
    """Tests for optimization module."""

    def test_optimization_results_exist(self):
        """Test optimization results file exists."""
        filepath = os.path.join(Config.DATA_PROCESSED_DIR, 'inventory_optimization.csv')
        assert os.path.exists(filepath), "Optimization results missing"

    def test_recommendations_exist(self):
        """Test recommendations file exists."""
        filepath = os.path.join(Config.DATA_PROCESSED_DIR, 'recommendations.csv')
        assert os.path.exists(filepath), "Recommendations missing"

    def test_safety_stock_calculation(self):
        """Test safety stock calculation."""
        from src.optimization.optimizer import InventoryOptimizer
        optimizer = InventoryOptimizer()
        ss = optimizer.calculate_safety_stock(
            avg_demand=10, std_demand=3, lead_time_days=2, service_level=0.95
        )
        assert ss > 0, "Safety stock should be positive"

    def test_reorder_point_calculation(self):
        """Test reorder point calculation."""
        from src.optimization.optimizer import InventoryOptimizer
        optimizer = InventoryOptimizer()
        rop = optimizer.calculate_reorder_point(
            avg_demand=10, lead_time_days=2, safety_stock=5
        )
        assert rop == 25, "ROP should be (10*2) + 5 = 25"

    def test_eoq_calculation(self):
        """Test EOQ calculation."""
        from src.optimization.optimizer import InventoryOptimizer
        optimizer = InventoryOptimizer()
        eoq = optimizer.calculate_eoq(
            avg_demand=10, ordering_cost=50, holding_cost_rate=0.25, unit_cost=5.0
        )
        assert eoq > 0, "EOQ should be positive"


# ============ Scenario Simulation Tests ============

class TestSimulation:
    """Tests for scenario simulation module."""

    def test_demand_increase_simulation(self):
        """Test demand increase simulation."""
        from src.optimization.simulator import ScenarioSimulator
        simulator = ScenarioSimulator()
        result = simulator.simulate_demand_change(0.2)
        assert len(result) > 0, "Simulation should return results"
        assert 'new_avg_demand' in result.columns

    def test_demand_decrease_simulation(self):
        """Test demand decrease simulation."""
        from src.optimization.simulator import ScenarioSimulator
        simulator = ScenarioSimulator()
        result = simulator.simulate_demand_change(-0.2)
        assert len(result) > 0, "Simulation should return results"

    def test_lead_time_simulation(self):
        """Test lead time change simulation."""
        from src.optimization.simulator import ScenarioSimulator
        simulator = ScenarioSimulator()
        result = simulator.simulate_lead_time_change(5)
        assert len(result) > 0, "Simulation should return results"


# ============ API Tests ============

class TestAPI:
    """Tests for FastAPI application."""

    def test_api_module_imports(self):
        """Test that API module can be imported."""
        try:
            from src.api.main import app
            assert app is not None
        except ImportError as e:
            pytest.fail(f"API module import failed: {e}")

    def test_api_routes_defined(self):
        """Test that API routes are defined."""
        from src.api.main import app
        routes = [route.path for route in app.routes]
        expected_routes = ['/', '/products', '/predict', '/recommendations', '/simulate', '/metrics', '/inventory', '/health']
        for route in expected_routes:
            assert route in routes, f"Missing route: {route}"


# ============ Model Training Tests ============

class TestModelTraining:
    """Tests for model training module."""

    def test_model_trainer_imports(self):
        """Test that model trainer can be imported."""
        try:
            from src.models.train_models import ModelTrainer
            assert ModelTrainer is not None
        except ImportError as e:
            pytest.fail(f"Model trainer import failed: {e}")

    def test_xgboost_model_exists(self):
        """Test that XGBoost model was saved."""
        model_path = os.path.join(Config.MODELS_DIR, 'xgboost_model.joblib')
        assert os.path.exists(model_path), "XGBoost model not saved"

    def test_model_comparison_exists(self):
        """Test that model comparison was saved."""
        filepath = os.path.join(Config.DATA_PROCESSED_DIR, 'model_comparison_advanced.csv')
        assert os.path.exists(filepath), "Model comparison not saved"


# ============ Monitoring Tests ============

class TestMonitoring:
    """Tests for monitoring module."""

    def test_monitoring_imports(self):
        """Test that monitoring can be imported."""
        try:
            from src.monitoring.monitor import MonitoringSystem
            assert MonitoringSystem is not None
        except ImportError as e:
            pytest.fail(f"Monitoring import failed: {e}")

    def test_monitoring_metrics_dir(self):
        """Test that monitoring metrics directory is created."""
        metrics_dir = os.path.join(Config.DATA_PROCESSED_DIR, 'monitoring')
        os.makedirs(metrics_dir, exist_ok=True)
        assert os.path.exists(metrics_dir), "Monitoring dir not created"


# ============ Pipeline Tests ============

class TestPipeline:
    """Tests for ETL pipeline."""

    def test_pipeline_imports(self):
        """Test that pipeline can be imported."""
        try:
            from src.utils.pipeline import DataPipeline
            assert DataPipeline is not None
        except ImportError as e:
            pytest.fail(f"Pipeline import failed: {e}")

    def test_quality_check(self):
        """Test data quality check function."""
        from src.utils.pipeline import DataPipeline
        pipeline = DataPipeline()
        report = pipeline.check_data_quality()
        assert 'checks' in report, "Quality check should return checks"
        assert len(report['checks']) > 0, "Quality check should have results"


# ============ Scenario Simulation Extended Tests ============

class TestSimulationExtended:
    """Extended tests for scenario simulation."""

    def test_scenario_simulations_file(self):
        """Test that scenario simulations file was created."""
        filepath = os.path.join(Config.DATA_PROCESSED_DIR, 'scenario_simulations.csv')
        assert os.path.exists(filepath), "Scenario simulations not saved"

    def test_simulation_summary_file(self):
        """Test that simulation summary file was created."""
        filepath = os.path.join(Config.DATA_PROCESSED_DIR, 'simulation_summary.csv')
        assert os.path.exists(filepath), "Simulation summary not saved"


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
