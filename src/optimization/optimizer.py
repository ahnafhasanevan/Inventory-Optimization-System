"""
Inventory Optimization Engine.

Implements:
- Safety Stock Calculation
- Reorder Point (ROP) Optimization
- Economic Order Quantity (EOQ)
- Lead Time Variability Handling
- Multi-SKU Optimization using PuLP (Linear Programming)
"""

import os
import sys
import logging
import pandas as pd
import numpy as np
from scipy import stats

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config.config import Config

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class InventoryOptimizer:
    """Core inventory optimization calculations."""

    def __init__(self, product_summary_path=None, inventory_path=None):
        self.product_summary_path = product_summary_path or os.path.join(
            Config.DATA_PROCESSED_DIR, 'top_products_summary.csv'
        )
        self.inventory_path = inventory_path
        self.product_summary = None
        self.inventory = None
        self.optimization_results = None

    def load_data(self):
        """Load product summary and inventory data."""
        logger.info('Loading product summary from %s', self.product_summary_path)
        self.product_summary = pd.read_csv(self.product_summary_path)
        
        if self.inventory_path and os.path.exists(self.inventory_path):
            self.inventory = pd.read_csv(self.inventory_path)
            logger.info('Loaded inventory data: %d products', len(self.inventory))
        else:
            logger.info('No inventory file found, will use defaults')
        
        logger.info('Loaded %d products', len(self.product_summary))

    def calculate_safety_stock(self, avg_demand, std_demand, lead_time_days, service_level=0.95):
        """Calculate safety stock using the standard formula.
        
        Safety Stock = Z * sigma_d * sqrt(lead_time)
        where Z is the service level factor (z-score)
        
        Args:
            avg_demand: Average daily demand
            std_demand: Standard deviation of daily demand
            lead_time_days: Lead time in days
            service_level: Target service level (0.95 = 95%)
        
        Returns:
            float: Safety stock quantity
        """
        z_score = stats.norm.ppf(service_level)
        safety_stock = z_score * std_demand * np.sqrt(lead_time_days)
        return max(0, safety_stock)

    def calculate_reorder_point(self, avg_demand, lead_time_days, safety_stock):
        """Calculate Reorder Point (ROP).
        
        ROP = (Average Demand * Lead Time) + Safety Stock
        
        Args:
            avg_demand: Average daily demand
            lead_time_days: Lead time in days
            safety_stock: Safety stock quantity
        
        Returns:
            float: Reorder point quantity
        """
        rop = (avg_demand * lead_time_days) + safety_stock
        return max(0, rop)

    def calculate_eoq(self, avg_demand, ordering_cost, holding_cost_rate=0.25, unit_cost=1.0):
        """Calculate Economic Order Quantity (EOQ).
        
        EOQ = sqrt((2 * Demand * Ordering Cost) / Holding Cost)
        Holding Cost = Holding Cost Rate * Unit Cost
        
        Args:
            avg_demand: Average daily demand (annualize it)
            ordering_cost: Cost per order (setup cost)
            holding_cost_rate: Annual holding cost as fraction of unit cost
            unit_cost: Cost per unit
        
        Returns:
            float: Economic order quantity
        """
        annual_demand = avg_demand * 365
        holding_cost = holding_cost_rate * unit_cost
        
        if holding_cost == 0 or annual_demand == 0:
            return avg_demand * 30  # Default to 1 month
        
        eoq = np.sqrt((2 * annual_demand * ordering_cost) / holding_cost)
        return max(1, eoq)

    def calculate_lead_time_variability(self, lead_time_mean, lead_time_std, service_level=0.95):
        """Calculate safety stock accounting for lead time variability.
        
        Args:
            lead_time_mean: Average lead time in days
            lead_time_std: Standard deviation of lead time
            service_level: Target service level
        
        Returns:
            float: Additional safety stock for lead time variability
        """
        z_score = stats.norm.ppf(service_level)
        lt_safety = z_score * lead_time_std * np.sqrt(lead_time_mean)
        return max(0, lt_safety)

    def optimize_single_product(self, product_row, current_stock=None, lead_time_days=2,
                                 service_level=0.95, ordering_cost=50, holding_cost_rate=0.25,
                                 unit_cost=None):
        """Optimize inventory parameters for a single product.
        
        Args:
            product_row: Series with product summary data
            current_stock: Current inventory level
            lead_time_days: Supplier lead time
            service_level: Target service level (0.95 = 95%)
            ordering_cost: Cost per order
            holding_cost_rate: Annual holding cost rate
            unit_cost: Unit cost (if None, use random)
        
        Returns:
            dict: Optimization results
        """
        avg_demand = product_row.get('avg_daily_demand', 1.0)
        std_demand = product_row.get('std_daily_demand', 0.5)
        
        if unit_cost is None:
            unit_cost = np.random.uniform(2.0, 10.0)
        
        # Calculate safety stock
        safety_stock = self.calculate_safety_stock(
            avg_demand, std_demand, lead_time_days, service_level
        )
        
        # Calculate reorder point
        reorder_point = self.calculate_reorder_point(
            avg_demand, lead_time_days, safety_stock
        )
        
        # Calculate EOQ
        eoq = self.calculate_eoq(
            avg_demand, ordering_cost, holding_cost_rate, unit_cost
        )
        
        # Calculate stockout risk
        if current_stock is not None and avg_demand > 0:
            days_until_stockout = current_stock / avg_demand
            stockout_risk = 1.0 / (1 + np.exp(days_until_stockout - lead_time_days))
        else:
            days_until_stockout = np.nan
            stockout_risk = 0.5
        
        # Annual costs
        annual_demand = avg_demand * 365
        orders_per_year = annual_demand / eoq if eoq > 0 else 1
        annual_ordering_cost = orders_per_year * ordering_cost
        annual_holding_cost = (safety_stock + eoq / 2) * holding_cost_rate * unit_cost
        total_annual_cost = annual_ordering_cost + annual_holding_cost
        
        return {
            'product_id': product_row.get('product_id'),
            'product_name': product_row.get('product_name'),
            'avg_daily_demand': avg_demand,
            'std_daily_demand': std_demand,
            'current_stock': current_stock,
            'safety_stock': round(safety_stock, 2),
            'reorder_point': round(reorder_point, 2),
            'eoq': round(eoq, 2),
            'days_until_stockout': round(days_until_stockout, 1) if not np.isnan(days_until_stockout) else None,
            'stockout_risk': round(stockout_risk, 4),
            'lead_time_days': lead_time_days,
            'service_level': service_level,
            'unit_cost': round(unit_cost, 2),
            'annual_ordering_cost': round(annual_ordering_cost, 2),
            'annual_holding_cost': round(annual_holding_cost, 2),
            'total_annual_cost': round(total_annual_cost, 2)
        }

    def optimize_all_products(self, lead_time_days=2, service_level=0.95):
        """Optimize inventory for all products.
        
        Args:
            lead_time_days: Default lead time
            service_level: Target service level
        """
        if self.product_summary is None:
            self.load_data()
        
        logger.info('Optimizing inventory for %d products', len(self.product_summary))
        
        results = []
        for idx, row in self.product_summary.iterrows():
            # Simulate current stock (1-2 weeks of demand)
            current_stock = int(row['avg_daily_demand'] * np.random.uniform(7, 14))
            unit_cost = np.random.uniform(2.0, 10.0)
            
            result = self.optimize_single_product(
                row, current_stock=current_stock,
                lead_time_days=lead_time_days,
                service_level=service_level,
                unit_cost=unit_cost
            )
            results.append(result)
        
        self.optimization_results = pd.DataFrame(results)
        
        # Save results
        output_path = os.path.join(Config.DATA_PROCESSED_DIR, 'inventory_optimization.csv')
        self.optimization_results.to_csv(output_path, index=False)
        logger.info('Optimization results saved to %s', output_path)
        
        return self.optimization_results

    def generate_recommendations(self):
        """Generate inventory recommendations based on optimization results."""
        if self.optimization_results is None:
            logger.error('Run optimize_all_products() first')
            return None
        
        logger.info('Generating recommendations...')
        
        recommendations = []
        for _, row in self.optimization_results.iterrows():
            current = row['current_stock']
            rop = row['reorder_point']
            ss = row['safety_stock']
            eoq = row['eoq']
            stockout_risk = row['stockout_risk']
            
            if current <= ss:
                # Critical: below safety stock
                recommendations.append({
                    'product_id': row['product_id'],
                    'product_name': row['product_name'],
                    'recommendation_type': 'URGENT_REORDER',
                    'recommended_quantity': int(eoq),
                    'current_stock': int(current),
                    'reorder_point': round(rop, 2),
                    'safety_stock': round(ss, 2),
                    'stockout_risk': round(stockout_risk, 4),
                    'priority': 'critical',
                    'reason': f'Stock ({int(current)}) is below safety stock ({round(ss, 2)}). Immediate reorder required.'
                })
            elif current <= rop:
                # Warning: below reorder point
                recommendations.append({
                    'product_id': row['product_id'],
                    'product_name': row['product_name'],
                    'recommendation_type': 'REORDER',
                    'recommended_quantity': int(eoq),
                    'current_stock': int(current),
                    'reorder_point': round(rop, 2),
                    'safety_stock': round(ss, 2),
                    'stockout_risk': round(stockout_risk, 4),
                    'priority': 'high',
                    'reason': f'Stock ({int(current)}) is below reorder point ({round(rop, 2)}). Place order soon.'
                })
            elif current > rop + eoq:
                # Overstocked
                recommendations.append({
                    'product_id': row['product_id'],
                    'product_name': row['product_name'],
                    'recommendation_type': 'STOCK_REDUCTION',
                    'recommended_quantity': -int(current - rop),
                    'current_stock': int(current),
                    'reorder_point': round(rop, 2),
                    'safety_stock': round(ss, 2),
                    'stockout_risk': round(stockout_risk, 4),
                    'priority': 'low',
                    'reason': f'Overstocked. Current ({int(current)}) exceeds optimal level.'
                })
            else:
                # OK
                recommendations.append({
                    'product_id': row['product_id'],
                    'product_name': row['product_name'],
                    'recommendation_type': 'OK',
                    'recommended_quantity': 0,
                    'current_stock': int(current),
                    'reorder_point': round(rop, 2),
                    'safety_stock': round(ss, 2),
                    'stockout_risk': round(stockout_risk, 4),
                    'priority': 'low',
                    'reason': 'Inventory levels are optimal.'
                })
        
        recs_df = pd.DataFrame(recommendations)
        
        # Save recommendations
        output_path = os.path.join(Config.DATA_PROCESSED_DIR, 'recommendations.csv')
        recs_df.to_csv(output_path, index=False)
        logger.info('Recommendations saved to %s', output_path)
        
        # Summary
        print('\n' + '=' * 60)
        print('INVENTORY RECOMMENDATIONS SUMMARY')
        print('=' * 60)
        print(recs_df['recommendation_type'].value_counts().to_string())
        print(f'\nTotal products: {len(recs_df)}')
        print(f'Products needing reorder: {(recs_df["recommendation_type"].isin(["URGENT_REORDER", "REORDER"])).sum()}')
        
        return recs_df


class MultiSKUOptimizer:
    """Multi-SKU optimization using linear programming (PuLP).
    
    Optimizes inventory allocation across multiple SKUs to:
    - Minimize total inventory cost
    - Balance holding cost vs stockout cost
    - Respect budget and capacity constraints
    """

    def __init__(self, optimization_results_path=None):
        self.optimization_results_path = optimization_results_path or os.path.join(
            Config.DATA_PROCESSED_DIR, 'inventory_optimization.csv'
        )
        self.products = None
        self.optimal_solution = None

    def load_data(self):
        """Load optimization results."""
        self.products = pd.read_csv(self.optimization_results_path)
        logger.info('Loaded %d products for multi-SKU optimization', len(self.products))

    def optimize(self, budget=None, warehouse_capacity=None, min_service_level=0.95):
        """Run multi-SKU optimization using PuLP.
        
        Args:
            budget: Total budget constraint (None = no constraint)
            warehouse_capacity: Max units in warehouse (None = no constraint)
            min_service_level: Minimum service level target
        """
        import pulp
        
        if self.products is None:
            self.load_data()
        
        products = self.products.copy()
        n = len(products)
        
        logger.info('Setting up multi-SKU optimization for %d products', n)
        
        # Create problem
        prob = pulp.LpProblem("MultiSKU_Inventory_Optimization", pulp.LpMinimize)
        
        # Decision variables: order quantities for each product
        order_qty = pulp.LpVariable.dicts("order_qty", 
                                           range(n), 
                                           lowBound=0, 
                                           cat='Continuous')
        
        # Safety stock variables (can be adjusted)
        safety_stock = pulp.LpVariable.dicts("safety_stock", 
                                              range(n), 
                                              lowBound=0, 
                                              cat='Continuous')
        
        # Objective: Minimize total inventory cost
        # = Holding cost + Stockout penalty (ordering cost uses fixed EOQ)
        total_cost = []
        for i in range(n):
            product = products.iloc[i]
            # Holding cost: (safety_stock + order_qty/2) * holding_cost_rate * unit_cost
            holding_cost = (safety_stock[i] + order_qty[i] / 2) * 0.25 * product['unit_cost']
            # Stockout penalty: risk * daily_demand * penalty_per_day * unit_cost
            stockout_penalty = product['stockout_risk'] * product['avg_daily_demand'] * 30 * product['unit_cost']
            
            total_cost.append(holding_cost + stockout_penalty)
        
        prob += pulp.lpSum(total_cost), "Total_Inventory_Cost"
        
        # Constraint: Budget
        if budget is not None:
            prob += pulp.lpSum([order_qty[i] * products.iloc[i]['unit_cost'] for i in range(n)]) <= budget, "Budget_Constraint"
        
        # Constraint: Warehouse capacity
        if warehouse_capacity is not None:
            prob += pulp.lpSum([order_qty[i] + safety_stock[i] for i in range(n)]) <= warehouse_capacity, "Capacity_Constraint"
        
        # Constraint: Service level (safety stock must be sufficient)
        z_score = stats.norm.ppf(min_service_level)
        for i in range(n):
            product = products.iloc[i]
            min_ss = z_score * product['std_daily_demand'] * np.sqrt(product['lead_time_days'])
            prob += safety_stock[i] >= min_ss, f"Min_SS_{i}"
        
        # Constraint: Order quantity must be at least 1 for products with demand
        for i in range(n):
            if products.iloc[i]['avg_daily_demand'] > 0:
                prob += order_qty[i] >= 1, f"Min_Order_{i}"
        
        # Solve
        logger.info('Solving optimization problem...')
        prob.solve(pulp.PULP_CBC_CMD(msg=0))
        
        status = pulp.LpStatus[prob.status]
        logger.info('Optimization status: %s', status)
        
        if status == 'Optimal':
            results = []
            for i in range(n):
                product = products.iloc[i]
                results.append({
                    'product_id': product['product_id'],
                    'product_name': product['product_name'],
                    'optimal_order_qty': round(order_qty[i].varValue, 2),
                    'optimal_safety_stock': round(safety_stock[i].varValue, 2),
                    'current_stock': int(product['current_stock']),
                    'avg_daily_demand': round(product['avg_daily_demand'], 2),
                    'unit_cost': round(product['unit_cost'], 2),
                    'status': 'OPTIMAL'
                })
            
            self.optimal_solution = pd.DataFrame(results)
            total_cost_value = pulp.value(prob.objective)
            logger.info('Optimal total cost: %.2f', total_cost_value)
            
            # Save results
            output_path = os.path.join(Config.DATA_PROCESSED_DIR, 'multi_sku_optimization.csv')
            self.optimal_solution.to_csv(output_path, index=False)
            logger.info('Multi-SKU optimization results saved to %s', output_path)
            
            return self.optimal_solution
        else:
            logger.warning('Optimization did not find optimal solution. Status: %s', status)
            return None

    def generate_optimization_report(self):
        """Generate summary report of multi-SKU optimization."""
        if self.optimal_solution is None:
            logger.error('Run optimize() first')
            return None
        
        sol = self.optimal_solution
        
        print('\n' + '=' * 60)
        print('MULTI-SKU OPTIMIZATION REPORT')
        print('=' * 60)
        print(f'Total products optimized: {len(sol)}')
        print(f'Total units to order: {sol["optimal_order_qty"].sum():.0f}')
        print(f'Total safety stock: {sol["optimal_safety_stock"].sum():.0f}')
        print(f'Total inventory value: ${(sol["optimal_order_qty"] * sol["unit_cost"]).sum():.2f}')
        print(f'\nTop 10 products by order quantity:')
        top10 = sol.nlargest(10, 'optimal_order_qty')[['product_name', 'optimal_order_qty', 'avg_daily_demand']]
        print(top10.to_string(index=False))
        
        return sol


def main():
    """Main entry point for optimization."""
    import argparse
    parser = argparse.ArgumentParser(description='Run inventory optimization')
    parser.add_argument('--budget', type=float, default=None, help='Total budget constraint')
    parser.add_argument('--capacity', type=float, default=None, help='Warehouse capacity')
    parser.add_argument('--service-level', type=float, default=0.95, help='Target service level')
    args = parser.parse_args()

    # Single product optimization
    optimizer = InventoryOptimizer()
    optimizer.optimize_all_products(service_level=args.service_level)
    optimizer.generate_recommendations()
    
    # Multi-SKU optimization
    multi_optimizer = MultiSKUOptimizer()
    multi_optimizer.optimize(budget=args.budget, warehouse_capacity=args.capacity)
    multi_optimizer.generate_optimization_report()


if __name__ == '__main__':
    main()
