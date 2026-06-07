"""
Scenario Simulation Engine.

Implements what-if analysis for inventory scenarios:
- What if demand changes?
- What if lead time changes?
- What if budget constraints change?
- What if service level targets change?
"""

import os
import sys
import logging
import pandas as pd
import numpy as np
from datetime import datetime

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config.config import Config
from src.optimization.optimizer import InventoryOptimizer

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class ScenarioSimulator:
    """Simulate different inventory scenarios for what-if analysis."""

    def __init__(self, optimization_results_path=None, forecasts_path=None):
        self.optimization_results_path = optimization_results_path or os.path.join(
            Config.DATA_PROCESSED_DIR, 'inventory_optimization.csv'
        )
        self.forecasts_path = forecasts_path or os.path.join(
            Config.DATA_PROCESSED_DIR, 'baseline_forecasts.csv'
        )
        self.products = None
        self.forecasts = None
        self.simulation_results = []

    def load_data(self):
        """Load optimization results and forecasts."""
        self.products = pd.read_csv(self.optimization_results_path)
        logger.info('Loaded %d products', len(self.products))
        
        if os.path.exists(self.forecasts_path):
            self.forecasts = pd.read_csv(self.forecasts_path, parse_dates=['forecast_date'])
            logger.info('Loaded forecasts: %d records', len(self.forecasts))

    def simulate_demand_change(self, demand_change_pct, lead_time_days=2, service_level=0.95):
        """Simulate what happens if demand changes.
        
        Args:
            demand_change_pct: Percentage change in demand (e.g., 0.2 = +20%, -0.1 = -10%)
            lead_time_days: Lead time in days
            service_level: Target service level
        
        Returns:
            dict: Simulation results
        """
        if self.products is None:
            self.load_data()
        
        logger.info('Simulating demand change: %.1f%%', demand_change_pct * 100)
        
        results = []
        for _, product in self.products.iterrows():
            # Adjust demand
            new_avg_demand = product['avg_daily_demand'] * (1 + demand_change_pct)
            new_std_demand = product['std_daily_demand'] * (1 + abs(demand_change_pct))
            
            # Recalculate inventory parameters
            optimizer = InventoryOptimizer()
            new_safety_stock = optimizer.calculate_safety_stock(
                new_avg_demand, new_std_demand, lead_time_days, service_level
            )
            new_reorder_point = optimizer.calculate_reorder_point(
                new_avg_demand, lead_time_days, new_safety_stock
            )
            new_eoq = optimizer.calculate_eoq(new_avg_demand, 50, 0.25, product['unit_cost'])
            
            # Calculate stockout risk with current stock
            current_stock = product['current_stock']
            days_until_stockout = current_stock / new_avg_demand if new_avg_demand > 0 else np.inf
            stockout_risk = 1.0 / (1 + np.exp(days_until_stockout - lead_time_days))
            
            # Cost impact
            old_annual_cost = product['total_annual_cost']
            new_annual_ordering = (new_avg_demand * 365 / new_eoq * 50) if new_eoq > 0 else 0
            new_annual_holding = (new_safety_stock + new_eoq / 2) * 0.25 * product['unit_cost']
            new_annual_cost = new_annual_ordering + new_annual_holding
            cost_change_pct = ((new_annual_cost - old_annual_cost) / old_annual_cost * 100) if old_annual_cost > 0 else 0
            
            results.append({
                'product_id': product['product_id'],
                'product_name': product['product_name'],
                'scenario': f'demand_change_{int(demand_change_pct*100)}pct',
                'original_avg_demand': round(product['avg_daily_demand'], 2),
                'new_avg_demand': round(new_avg_demand, 2),
                'original_safety_stock': round(product['safety_stock'], 2),
                'new_safety_stock': round(new_safety_stock, 2),
                'original_reorder_point': round(product['reorder_point'], 2),
                'new_reorder_point': round(new_reorder_point, 2),
                'original_eoq': round(product['eoq'], 2),
                'new_eoq': round(new_eoq, 2),
                'stockout_risk': round(stockout_risk, 4),
                'days_until_stockout': round(days_until_stockout, 1) if days_until_stockout != np.inf else None,
                'original_annual_cost': round(old_annual_cost, 2),
                'new_annual_cost': round(new_annual_cost, 2),
                'cost_change_pct': round(cost_change_pct, 2)
            })
        
        results_df = pd.DataFrame(results)
        self.simulation_results.append({
            'scenario': f'demand_change_{int(demand_change_pct*100)}pct',
            'timestamp': datetime.now().isoformat(),
            'results': results_df
        })
        
        # Summary
        print(f'\n{"="*60}')
        print(f'DEMAND CHANGE SIMULATION: {int(demand_change_pct*100)}%')
        print(f'{"="*60}')
        print(f'Products analyzed: {len(results_df)}')
        print(f'Avg stockout risk: {results_df["stockout_risk"].mean():.4f}')
        print(f'Avg cost change: {results_df["cost_change_pct"].mean():.2f}%')
        print(f'Products with stockout risk > 50%: {(results_df["stockout_risk"] > 0.5).sum()}')
        
        return results_df

    def simulate_lead_time_change(self, new_lead_time_days, service_level=0.95):
        """Simulate what happens if lead time changes.
        
        Args:
            new_lead_time_days: New lead time in days
            service_level: Target service level
        
        Returns:
            dict: Simulation results
        """
        if self.products is None:
            self.load_data()
        
        logger.info('Simulating lead time change to %d days', new_lead_time_days)
        
        results = []
        for _, product in self.products.iterrows():
            optimizer = InventoryOptimizer()
            
            # Recalculate with new lead time
            new_safety_stock = optimizer.calculate_safety_stock(
                product['avg_daily_demand'], product['std_daily_demand'],
                new_lead_time_days, service_level
            )
            new_reorder_point = optimizer.calculate_reorder_point(
                product['avg_daily_demand'], new_lead_time_days, new_safety_stock
            )
            
            current_stock = product['current_stock']
            days_until_stockout = current_stock / product['avg_daily_demand'] if product['avg_daily_demand'] > 0 else np.inf
            stockout_risk = 1.0 / (1 + np.exp(days_until_stockout - new_lead_time_days))
            
            results.append({
                'product_id': product['product_id'],
                'product_name': product['product_name'],
                'scenario': f'lead_time_{new_lead_time_days}days',
                'original_lead_time': product['lead_time_days'],
                'new_lead_time': new_lead_time_days,
                'original_safety_stock': round(product['safety_stock'], 2),
                'new_safety_stock': round(new_safety_stock, 2),
                'original_reorder_point': round(product['reorder_point'], 2),
                'new_reorder_point': round(new_reorder_point, 2),
                'stockout_risk': round(stockout_risk, 4),
                'days_until_stockout': round(days_until_stockout, 1) if days_until_stockout != np.inf else None,
                'additional_stock_needed': max(0, round(new_reorder_point - current_stock, 2))
            })
        
        results_df = pd.DataFrame(results)
        self.simulation_results.append({
            'scenario': f'lead_time_{new_lead_time_days}days',
            'timestamp': datetime.now().isoformat(),
            'results': results_df
        })
        
        print(f'\n{"="*60}')
        print(f'LEAD TIME CHANGE SIMULATION: {new_lead_time_days} days')
        print(f'{"="*60}')
        print(f'Products analyzed: {len(results_df)}')
        print(f'Avg stockout risk: {results_df["stockout_risk"].mean():.4f}')
        print(f'Total additional stock needed: {results_df["additional_stock_needed"].sum():.0f} units')
        
        return results_df

    def simulate_service_level_change(self, new_service_level, lead_time_days=2):
        """Simulate what happens if service level target changes.
        
        Args:
            new_service_level: New service level (e.g., 0.98 = 98%)
            lead_time_days: Lead time in days
        
        Returns:
            dict: Simulation results
        """
        if self.products is None:
            self.load_data()
        
        logger.info('Simulating service level change to %.2f', new_service_level)
        
        results = []
        for _, product in self.products.iterrows():
            optimizer = InventoryOptimizer()
            
            new_safety_stock = optimizer.calculate_safety_stock(
                product['avg_daily_demand'], product['std_daily_demand'],
                lead_time_days, new_service_level
            )
            new_reorder_point = optimizer.calculate_reorder_point(
                product['avg_daily_demand'], lead_time_days, new_safety_stock
            )
            
            # Calculate new holding cost
            new_holding_cost = (new_safety_stock + product['eoq'] / 2) * 0.25 * product['unit_cost']
            old_holding_cost = product['annual_holding_cost']
            holding_cost_increase_pct = ((new_holding_cost - old_holding_cost) / old_holding_cost * 100) if old_holding_cost > 0 else 0
            
            results.append({
                'product_id': product['product_id'],
                'product_name': product['product_name'],
                'scenario': f'service_level_{int(new_service_level*100)}pct',
                'original_service_level': product['service_level'],
                'new_service_level': new_service_level,
                'original_safety_stock': round(product['safety_stock'], 2),
                'new_safety_stock': round(new_safety_stock, 2),
                'original_reorder_point': round(product['reorder_point'], 2),
                'new_reorder_point': round(new_reorder_point, 2),
                'holding_cost_increase_pct': round(holding_cost_increase_pct, 2),
                'additional_inventory_value': round((new_safety_stock - product['safety_stock']) * product['unit_cost'], 2)
            })
        
        results_df = pd.DataFrame(results)
        self.simulation_results.append({
            'scenario': f'service_level_{int(new_service_level*100)}pct',
            'timestamp': datetime.now().isoformat(),
            'results': results_df
        })
        
        print(f'\n{"="*60}')
        print(f'SERVICE LEVEL CHANGE SIMULATION: {int(new_service_level*100)}%')
        print(f'{"="*60}')
        print(f'Products analyzed: {len(results_df)}')
        print(f'Avg safety stock increase: {results_df["new_safety_stock"].mean() - results_df["original_safety_stock"].mean():.2f} units')
        print(f'Total additional inventory value: ${results_df["additional_inventory_value"].sum():.2f}')
        
        return results_df

    def run_multiple_scenarios(self):
        """Run a suite of common scenarios."""
        logger.info('Running multiple scenarios...')
        
        scenarios = []
        
        # Demand scenarios
        for change in [-0.3, -0.2, -0.1, 0.1, 0.2, 0.3]:
            result = self.simulate_demand_change(change)
            scenarios.append({'type': 'demand_change', 'parameter': change, 'results': result})
        
        # Lead time scenarios
        for lt in [1, 3, 5, 7]:
            result = self.simulate_lead_time_change(lt)
            scenarios.append({'type': 'lead_time_change', 'parameter': lt, 'results': result})
        
        # Service level scenarios
        for sl in [0.90, 0.95, 0.98, 0.99]:
            result = self.simulate_service_level_change(sl)
            scenarios.append({'type': 'service_level_change', 'parameter': sl, 'results': result})
        
        # Save all scenarios
        all_results = []
        for s in scenarios:
            df = s['results']
            df['scenario_type'] = s['type']
            df['scenario_parameter'] = s['parameter']
            all_results.append(df)
        
        combined = pd.concat(all_results, ignore_index=True)
        output_path = os.path.join(Config.DATA_PROCESSED_DIR, 'scenario_simulations.csv')
        combined.to_csv(output_path, index=False)
        logger.info('All scenarios saved to %s', output_path)
        
        return scenarios

    def save_simulation_summary(self):
        """Save summary of all simulations."""
        if not self.simulation_results:
            logger.warning('No simulation results to summarize')
            return None
        
        summaries = []
        for sim in self.simulation_results:
            results = sim['results']
            summary = {
                'scenario': sim['scenario'],
                'timestamp': sim['timestamp'],
                'n_products': len(results),
            }
            
            if 'stockout_risk' in results.columns:
                summary['avg_stockout_risk'] = results['stockout_risk'].mean()
                summary['max_stockout_risk'] = results['stockout_risk'].max()
                summary['products_high_risk'] = (results['stockout_risk'] > 0.5).sum()
            
            if 'cost_change_pct' in results.columns:
                summary['avg_cost_change'] = results['cost_change_pct'].mean()
            
            if 'additional_stock_needed' in results.columns:
                summary['total_additional_stock'] = results['additional_stock_needed'].sum()
            
            summaries.append(summary)
        
        summary_df = pd.DataFrame(summaries)
        output_path = os.path.join(Config.DATA_PROCESSED_DIR, 'simulation_summary.csv')
        summary_df.to_csv(output_path, index=False)
        logger.info('Simulation summary saved to %s', output_path)
        
        return summary_df


def main():
    """Main entry point for scenario simulation."""
    import argparse
    parser = argparse.ArgumentParser(description='Run scenario simulations')
    parser.add_argument('--all', action='store_true', help='Run all scenarios')
    parser.add_argument('--demand-change', type=float, default=None, help='Simulate demand change (e.g., 0.2 for +20%%)')
    parser.add_argument('--lead-time', type=int, default=None, help='Simulate lead time change (days)')
    parser.add_argument('--service-level', type=float, default=None, help='Simulate service level change (e.g., 0.98)')
    args = parser.parse_args()

    simulator = ScenarioSimulator()
    
    if args.all:
        simulator.run_multiple_scenarios()
        simulator.save_simulation_summary()
    elif args.demand_change is not None:
        simulator.simulate_demand_change(args.demand_change)
    elif args.lead_time is not None:
        simulator.simulate_lead_time_change(args.lead_time)
    elif args.service_level is not None:
        simulator.simulate_service_level_change(args.service_level)
    else:
        logger.info('Running default scenarios...')
        simulator.run_multiple_scenarios()
        simulator.save_simulation_summary()


if __name__ == '__main__':
    main()
