"""
Monitoring System for Inventory Optimization.

Tracks:
- Forecast accuracy daily
- Prediction errors
- Model degradation alerts
- Performance metrics over time
"""

import os
import sys
import logging
import json
from datetime import datetime, timedelta
import pandas as pd
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config.config import Config

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class MonitoringSystem:
    """Monitor forecast accuracy and system performance."""

    def __init__(self, metrics_dir=None):
        self.metrics_dir = metrics_dir or os.path.join(Config.DATA_PROCESSED_DIR, 'monitoring')
        os.makedirs(self.metrics_dir, exist_ok=True)
        self.alerts = []

    def log_prediction(self, product_id, model_name, forecast_date, predicted_demand, actual_demand=None):
        """Log a prediction with optional actual value.
        
        Args:
            product_id: Product ID
            model_name: Name of the model
            forecast_date: Date of forecast
            predicted_demand: Predicted demand value
            actual_demand: Actual demand (if available)
        """
        log_entry = {
            'timestamp': datetime.now().isoformat(),
            'product_id': product_id,
            'model_name': model_name,
            'forecast_date': forecast_date,
            'predicted_demand': predicted_demand,
            'actual_demand': actual_demand
        }
        
        if actual_demand is not None:
            error = actual_demand - predicted_demand
            abs_error = abs(error)
            pct_error = (abs_error / actual_demand * 100) if actual_demand > 0 else 0
            
            log_entry.update({
                'error': error,
                'abs_error': abs_error,
                'pct_error': pct_error
            })
        
        # Append to log file
        log_path = os.path.join(self.metrics_dir, 'prediction_log.jsonl')
        with open(log_path, 'a') as f:
            f.write(json.dumps(log_entry) + '\n')
        
        return log_entry

    def calculate_accuracy_metrics(self, days=30):
        """Calculate accuracy metrics over the last N days.
        
        Args:
            days: Number of days to look back
        
        Returns:
            dict: Accuracy metrics
        """
        log_path = os.path.join(self.metrics_dir, 'prediction_log.jsonl')
        
        if not os.path.exists(log_path):
            logger.warning("No prediction log found")
            return None
        
        # Load log
        logs = []
        with open(log_path, 'r') as f:
            for line in f:
                logs.append(json.loads(line))
        
        if not logs:
            return None
        
        df = pd.DataFrame(logs)
        
        # Filter to last N days
        cutoff = datetime.now() - timedelta(days=days)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df = df[df['timestamp'] >= cutoff]
        
        # Only include entries with actual values
        df = df[df['actual_demand'].notna()]
        
        if len(df) == 0:
            return None
        
        # Calculate metrics
        errors = df['error'].values
        abs_errors = df['abs_error'].values
        pct_errors = df['pct_error'].values
        
        metrics = {
            'n_predictions': len(df),
            'mae': float(np.mean(abs_errors)),
            'rmse': float(np.sqrt(np.mean(errors ** 2))),
            'mape': float(np.mean(pct_errors)),
            'bias': float(np.mean(errors)),
            'model_breakdown': {}
        }
        
        # Metrics per model
        for model in df['model_name'].unique():
            model_df = df[df['model_name'] == model]
            metrics['model_breakdown'][model] = {
                'n_predictions': len(model_df),
                'mae': float(np.mean(model_df['abs_error'])),
                'mape': float(np.mean(model_df['pct_error']))
            }
        
        # Save metrics
        metrics_path = os.path.join(self.metrics_dir, 'accuracy_metrics.json')
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        
        return metrics

    def check_model_degradation(self, threshold_mape=50):
        """Check if model accuracy has degraded.
        
        Args:
            threshold_mape: MAPE threshold for degradation alert
        
        Returns:
            list: Degradation alerts
        """
        metrics = self.calculate_accuracy_metrics(days=7)
        
        if metrics is None:
            return []
        
        alerts = []
        
        # Check overall degradation
        if metrics['mape'] > threshold_mape:
            alert = {
                'type': 'model_degradation',
                'severity': 'warning',
                'message': f"Overall MAPE ({metrics['mape']:.2f}%) exceeds threshold ({threshold_mape}%)",
                'timestamp': datetime.now().isoformat(),
                'metrics': metrics
            }
            alerts.append(alert)
            self.alerts.append(alert)
        
        # Check per model
        for model, model_metrics in metrics.get('model_breakdown', {}).items():
            if model_metrics['mape'] > threshold_mape:
                alert = {
                    'type': 'model_degradation',
                    'severity': 'warning',
                    'message': f"Model {model} MAPE ({model_metrics['mape']:.2f}%) exceeds threshold",
                    'timestamp': datetime.now().isoformat(),
                    'model': model,
                    'metrics': model_metrics
                }
                alerts.append(alert)
                self.alerts.append(alert)
        
        return alerts

    def log_system_metrics(self, data_loaded=None, forecasts_generated=None):
        """Log system-level metrics.
        
        Args:
            data_loaded: Dict of data files loaded
            forecasts_generated: Number of forecasts generated
        """
        metrics = {
            'timestamp': datetime.now().isoformat(),
            'data_loaded': data_loaded or {},
            'forecasts_generated': forecasts_generated,
            'system_status': 'healthy'
        }
        
        # Check if key files exist
        required_files = [
            'top_products_daily_demand.csv',
            'inventory_optimization.csv',
            'recommendations.csv'
        ]
        
        for filename in required_files:
            filepath = os.path.join(Config.DATA_PROCESSED_DIR, filename)
            if not os.path.exists(filepath):
                metrics['system_status'] = 'degraded'
                metrics['missing_files'] = metrics.get('missing_files', [])
                metrics['missing_files'].append(filename)
        
        # Save metrics
        metrics_path = os.path.join(self.metrics_dir, 'system_metrics.json')
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        
        return metrics

    def generate_monitoring_report(self):
        """Generate a comprehensive monitoring report."""
        report = {
            'timestamp': datetime.now().isoformat(),
            'accuracy_metrics': self.calculate_accuracy_metrics(),
            'degradation_alerts': self.check_model_degradation(),
            'system_metrics': self.log_system_metrics(),
            'alerts_count': len(self.alerts)
        }
        
        # Save report
        report_path = os.path.join(self.metrics_dir, 'monitoring_report.json')
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        # Print summary
        print("\n" + "=" * 60)
        print("MONITORING REPORT")
        print("=" * 60)
        
        if report['accuracy_metrics']:
            print(f"\nForecast Accuracy (last 30 days):")
            print(f"  MAE:  {report['accuracy_metrics']['mae']:.4f}")
            print(f"  RMSE: {report['accuracy_metrics']['rmse']:.4f}")
            print(f"  MAPE: {report['accuracy_metrics']['mape']:.2f}%")
            print(f"  Bias: {report['accuracy_metrics']['bias']:.4f}")
        else:
            print("\nNo accuracy data available")
        
        print(f"\nDegradation Alerts: {len(report['degradation_alerts'])}")
        for alert in report['degradation_alerts'][:3]:
            print(f"  - {alert['message']}")
        
        print(f"\nSystem Status: {report['system_metrics']['system_status']}")
        
        return report

    def clear_alerts(self):
        """Clear all alerts."""
        self.alerts = []
        logger.info("Alerts cleared")


def main():
    """Main entry point for monitoring."""
    import argparse
    parser = argparse.ArgumentParser(description='Run monitoring system')
    parser.add_argument('--report', action='store_true', help='Generate monitoring report')
    parser.add_argument('--check-degradation', action='store_true', help='Check for model degradation')
    parser.add_argument('--threshold', type=float, default=50, help='MAPE threshold for degradation')
    args = parser.parse_args()

    monitor = MonitoringSystem()
    
    if args.report:
        monitor.generate_monitoring_report()
    elif args.check_degradation:
        alerts = monitor.check_model_degradation(threshold_mape=args.threshold)
        if alerts:
            print(f"\n⚠️  Found {len(alerts)} degradation alerts:")
            for alert in alerts:
                print(f"  - {alert['message']}")
        else:
            print("\n✓ No degradation detected")
    else:
        monitor.generate_monitoring_report()


if __name__ == '__main__':
    main()
