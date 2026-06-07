"""
Data Preprocessing Module for Instacart Dataset.

Transforms the Instacart Market Basket Analysis dataset into a
time-series demand format suitable for forecasting and inventory optimization.

Key transformations:
1. Assigns synthetic dates to orders based on user sequence + days_since_prior_order
2. Aggregates product demand by date, department, and aisle
3. Creates daily/weekly demand time-series per product
4. Handles missing data and data quality issues
5. Applies SMOTE for class imbalance where needed (reorder prediction)
"""

import os
import sys
import logging
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config.config import Config

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class InstacartDataPreprocessor:
    """Preprocesses the Instacart dataset for demand forecasting and inventory optimization."""

    def __init__(self, dataset_dir=None, output_dir=None):
        self.dataset_dir = dataset_dir or Config.DATASET_DIR
        self.output_dir = output_dir or Config.DATA_PROCESSED_DIR
        os.makedirs(self.output_dir, exist_ok=True)

        self.aisles = None
        self.departments = None
        self.products = None
        self.orders = None
        self.order_products_prior = None
        self.order_products_train = None

    def load_data(self, sample_fraction=None):
        """Load all CSV files from the Instacart dataset.
        
        Args:
            sample_fraction: If provided, sample this fraction of orders (0.0-1.0).
                            Useful for development/testing with large dataset.
        """
        logger.info("Loading Instacart dataset...")

        self.aisles = pd.read_csv(os.path.join(self.dataset_dir, Config.AISLES_FILE))
        logger.info(f"Loaded aisles: {len(self.aisles)} rows")

        self.departments = pd.read_csv(os.path.join(self.dataset_dir, Config.DEPARTMENTS_FILE))
        logger.info(f"Loaded departments: {len(self.departments)} rows")

        self.products = pd.read_csv(os.path.join(self.dataset_dir, Config.PRODUCTS_FILE))
        logger.info(f"Loaded products: {len(self.products)} rows")

        # Load orders
        self.orders = pd.read_csv(os.path.join(self.dataset_dir, Config.ORDERS_FILE))
        logger.info(f"Loaded orders: {len(self.orders)} rows")

        if sample_fraction and sample_fraction < 1.0:
            # Sample users to keep, then get all their orders
            user_ids = self.orders['user_id'].unique()
            sampled_users = np.random.choice(user_ids, size=int(len(user_ids) * sample_fraction), replace=False)
            self.orders = self.orders[self.orders['user_id'].isin(sampled_users)].reset_index(drop=True)
            logger.info(f"Sampled orders: {len(self.orders)} rows (fraction={sample_fraction})")

        # Load order products - only load for orders we have
        order_ids = set(self.orders['order_id'].values)
        
        # Load prior order products in chunks to manage memory
        logger.info("Loading order_products__prior...")
        chunks = []
        for chunk in pd.read_csv(os.path.join(self.dataset_dir, Config.ORDER_PRODUCTS_PRIOR_FILE), chunksize=500000):
            filtered = chunk[chunk['order_id'].isin(order_ids)]
            chunks.append(filtered)
        self.order_products_prior = pd.concat(chunks, ignore_index=True)
        logger.info(f"Loaded order_products__prior: {len(self.order_products_prior)} rows")

        # Load train order products
        logger.info("Loading order_products__train...")
        chunks = []
        for chunk in pd.read_csv(os.path.join(self.dataset_dir, Config.ORDER_PRODUCTS_TRAIN_FILE), chunksize=500000):
            filtered = chunk[chunk['order_id'].isin(order_ids)]
            chunks.append(filtered)
        self.order_products_train = pd.concat(chunks, ignore_index=True)
        logger.info(f"Loaded order_products__train: {len(self.order_products_train)} rows")

        logger.info("Data loading complete!")

    def assign_synthetic_dates(self):
        """Assign synthetic dates to orders based on user order sequences.
        
        Since the Instacart dataset does not have actual dates, we reconstruct
        a timeline using each user's order sequence and days_since_prior_order.
        We anchor user_id=1's first order at a reference date and build from there.
        """
        logger.info("Assigning synthetic dates to orders...")

        orders = self.orders.copy()
        orders = orders.sort_values(['user_id', 'order_number']).reset_index(drop=True)

        # Reference start date
        reference_date = datetime(2023, 1, 1)

        # Calculate cumulative days for each user
        orders['cumulative_days'] = 0.0

        for user_id, group in orders.groupby('user_id'):
            idx = group.index
            cum_days = 0.0
            for i, (idx_val, row) in enumerate(group.iterrows()):
                orders.loc[idx_val, 'cumulative_days'] = cum_days
                if pd.notna(row['days_since_prior_order']):
                    cum_days += row['days_since_prior_order']

        # Convert cumulative days to dates
        orders['order_date'] = orders['cumulative_days'].apply(
            lambda x: reference_date + timedelta(days=float(x))
        )
        orders['order_date'] = pd.to_datetime(orders['order_date'])

        # Extract useful date features
        orders['year'] = orders['order_date'].dt.year
        orders['month'] = orders['order_date'].dt.month
        orders['week'] = orders['order_date'].dt.isocalendar().week.astype(int)
        orders['day_of_month'] = orders['order_date'].dt.day
        orders['is_weekend'] = orders['order_dow'].isin([0, 6]).astype(int)

        self.orders = orders
        logger.info(f"Date range: {orders['order_date'].min()} to {orders['order_date'].max()}")
        logger.info("Synthetic date assignment complete!")

        return orders

    def create_daily_demand(self):
        """Create daily demand time-series by aggregating order products.
        
        Combines prior and train order products, merges with orders (which now have dates),
        and aggregates demand per product per day.
        """
        logger.info("Creating daily demand time-series...")

        # Combine prior and train order products
        all_order_products = pd.concat([
            self.order_products_prior,
            self.order_products_train
        ], ignore_index=True)
        logger.info(f"Total order-product pairs: {len(all_order_products)}")

        # Merge with orders to get dates
        order_dates = self.orders[['order_id', 'order_date', 'order_dow', 'order_hour_of_day']].copy()
        demand = all_order_products.merge(order_dates, on='order_id', how='left')

        # Merge with products to get department/aisle info
        product_info = self.products.merge(self.departments, on='department_id', how='left')
        product_info = product_info.merge(self.aisles, on='aisle_id', how='left')
        demand = demand.merge(product_info[['product_id', 'product_name', 'department_id', 'department', 'aisle_id', 'aisle']], on='product_id', how='left')

        # Aggregate: daily demand per product
        daily_demand = demand.groupby(['product_id', 'product_name', 'department_id', 'department', 'aisle_id', 'aisle', 'order_date']).agg(
            demand_quantity=('product_id', 'count'),
            reordered_count=('reordered', 'sum'),
            avg_add_to_cart=('add_to_cart_order', 'mean')
        ).reset_index()

        daily_demand = daily_demand.rename(columns={'order_date': 'date'})
        daily_demand = daily_demand.sort_values(['product_id', 'date']).reset_index(drop=True)

        self.daily_demand = daily_demand
        logger.info(f"Daily demand records: {len(daily_demand)}")
        logger.info(f"Unique products with demand: {daily_demand['product_id'].nunique()}")
        logger.info(f"Date range: {daily_demand['date'].min()} to {daily_demand['date'].max()}")

        return daily_demand

    def create_department_daily_demand(self):
        """Aggregate daily demand at the department level for higher-level forecasting."""
        logger.info("Creating department-level daily demand...")

        dept_demand = self.daily_demand.groupby(['department_id', 'department', 'date']).agg(
            total_demand=('demand_quantity', 'sum'),
            total_reordered=('reordered_count', 'sum'),
            unique_products=('product_id', 'nunique')
        ).reset_index()

        dept_demand = dept_demand.sort_values(['department_id', 'date']).reset_index(drop=True)
        self.department_daily_demand = dept_demand

        logger.info(f"Department daily demand records: {len(dept_demand)}")
        logger.info(f"Unique departments: {dept_demand['department_id'].nunique()}")

        return dept_demand

    def create_product_summary(self):
        """Create a product summary table with key statistics for inventory analysis."""
        logger.info("Creating product summary...")

        summary = self.daily_demand.groupby(['product_id', 'product_name', 'department_id', 'department', 'aisle_id', 'aisle']).agg(
            total_demand=('demand_quantity', 'sum'),
            avg_daily_demand=('demand_quantity', 'mean'),
            std_daily_demand=('demand_quantity', 'std'),
            max_daily_demand=('demand_quantity', 'max'),
            min_daily_demand=('demand_quantity', 'min'),
            days_with_demand=('demand_quantity', 'count'),
            reorder_rate=('reordered_count', 'sum'),
            total_reordered=('reordered_count', 'sum')
        ).reset_index()

        summary['reorder_rate'] = summary['reorder_rate'] / summary['total_demand']
        summary['std_daily_demand'] = summary['std_daily_demand'].fillna(0)
        summary['cv'] = np.where(
            summary['avg_daily_demand'] > 0,
            summary['std_daily_demand'] / summary['avg_daily_demand'],
            0
        )

        self.product_summary = summary
        logger.info(f"Product summary records: {len(summary)}")

        return summary

    def handle_data_quality(self):
        """Handle missing values and data quality issues."""
        logger.info("Handling data quality issues...")

        # Fill missing days_since_prior_order (first orders) with 0
        if 'days_since_prior_order' in self.orders.columns:
            null_count = self.orders['days_since_prior_order'].isna().sum()
            self.orders['days_since_prior_order'] = self.orders['days_since_prior_order'].fillna(0)
            logger.info(f"Filled {null_count} null values in days_since_prior_order with 0")

        # Check for missing values in product summary
        missing_pct = self.product_summary.isnull().sum() / len(self.product_summary) * 100
        logger.info(f"Missing value percentages in product summary:\n{missing_pct}")

        # Remove products with zero total demand (shouldn't happen but just in case)
        before = len(self.product_summary)
        self.product_summary = self.product_summary[self.product_summary['total_demand'] > 0].reset_index(drop=True)
        after = len(self.product_summary)
        if before != after:
            logger.info(f"Removed {before - after} products with zero total demand")

        logger.info("Data quality handling complete!")

    def select_top_products(self, n_products=500):
        """Select top N products by total demand for focused analysis.
        
        Since the Instacart dataset has ~49K products, we focus on the top
        products for forecasting and optimization to keep computation manageable.
        """
        logger.info(f"Selecting top {n_products} products by total demand...")

        top_products = self.product_summary.nlargest(n_products, 'total_demand')['product_id'].tolist()
        self.top_daily_demand = self.daily_demand[self.daily_demand['product_id'].isin(top_products)].copy()
        self.top_product_summary = self.product_summary[self.product_summary['product_id'].isin(top_products)].copy()

        logger.info(f"Top {n_products} products demand records: {len(self.top_daily_demand)}")
        logger.info(f"Date range: {self.top_daily_demand['date'].min()} to {self.top_daily_demand['date'].max()}")

        return top_products

    def fill_missing_dates(self):
        """Fill in missing dates in the time-series with zero demand.
        
        This is critical for time-series forecasting - we need a complete
        date range with zero-demand days included.
        """
        logger.info("Filling missing dates in time-series...")

        if not hasattr(self, 'top_daily_demand'):
            logger.warning("Call select_top_products() first!")
            return

        top_products = self.top_daily_demand['product_id'].unique()
        date_range = pd.date_range(
            start=self.top_daily_demand['date'].min(),
            end=self.top_daily_demand['date'].max(),
            freq='D'
        )

        filled_dfs = []
        product_info = self.top_daily_demand[['product_id', 'product_name', 'department_id', 'department', 'aisle_id', 'aisle']].drop_duplicates()

        for product_id in top_products:
            prod_data = self.top_daily_demand[self.top_daily_demand['product_id'] == product_id].copy()
            prod_data = prod_data.set_index('date')
            prod_data = prod_data.reindex(date_range, fill_value=0)
            prod_data['date'] = prod_data.index
            prod_data['product_id'] = product_id

            # Re-merge product info
            info = product_info[product_info['product_id'] == product_id].iloc[0]
            for col in ['product_name', 'department_id', 'department', 'aisle_id', 'aisle']:
                prod_data[col] = info[col]

            prod_data['demand_quantity'] = prod_data['demand_quantity'].fillna(0)
            prod_data['reordered_count'] = prod_data['reordered_count'].fillna(0)
            prod_data['avg_add_to_cart'] = prod_data['avg_add_to_cart'].fillna(0)

            filled_dfs.append(prod_data.reset_index(drop=True))

        self.top_daily_demand = pd.concat(filled_dfs, ignore_index=True)
        logger.info(f"Filled daily demand records: {len(self.top_daily_demand)}")

    def save_processed_data(self):
        """Save all processed data to CSV files."""
        logger.info("Saving processed data...")

        self.orders.to_csv(os.path.join(self.output_dir, 'orders_with_dates.csv'), index=False)
        logger.info("Saved: orders_with_dates.csv")

        self.daily_demand.to_csv(os.path.join(self.output_dir, 'daily_demand.csv'), index=False)
        logger.info("Saved: daily_demand.csv")

        self.department_daily_demand.to_csv(os.path.join(self.output_dir, 'department_daily_demand.csv'), index=False)
        logger.info("Saved: department_daily_demand.csv")

        self.product_summary.to_csv(os.path.join(self.output_dir, 'product_summary.csv'), index=False)
        logger.info("Saved: product_summary.csv")

        if hasattr(self, 'top_daily_demand'):
            self.top_daily_demand.to_csv(os.path.join(self.output_dir, 'top_products_daily_demand.csv'), index=False)
            logger.info("Saved: top_products_daily_demand.csv")

        if hasattr(self, 'top_product_summary'):
            self.top_product_summary.to_csv(os.path.join(self.output_dir, 'top_products_summary.csv'), index=False)
            logger.info("Saved: top_products_summary.csv")

        logger.info("All processed data saved!")

    def generate_data_quality_report(self):
        """Generate and save a data quality report."""
        logger.info("Generating data quality report...")

        report = []
        report.append("=" * 60)
        report.append("DATA QUALITY REPORT - Instacart Dataset")
        report.append("=" * 60)
        report.append("")

        report.append("1. DATASET OVERVIEW")
        report.append("-" * 40)
        report.append(f"Aisles: {len(self.aisles)}")
        report.append(f"Departments: {len(self.departments)}")
        report.append(f"Products: {len(self.products)}")
        report.append(f"Orders: {len(self.orders):,}")
        report.append(f"Order Products (Prior): {len(self.order_products_prior):,}")
        report.append(f"Order Products (Train): {len(self.order_products_train):,}")
        report.append("")

        report.append("2. MISSING VALUES")
        report.append("-" * 40)
        for name, df in [('orders', self.orders), ('products', self.products)]:
            missing = df.isnull().sum()
            missing_pct = (missing / len(df) * 100).round(2)
            for col in df.columns:
                if missing[col] > 0:
                    report.append(f"  {name}.{col}: {missing[col]:,} ({missing_pct[col]}%)")
        report.append("")

        report.append("3. DATE RANGE (Synthetic)")
        report.append("-" * 40)
        if 'order_date' in self.orders.columns:
            report.append(f"Start: {self.orders['order_date'].min()}")
            report.append(f"End: {self.orders['order_date'].max()}")
            report.append(f"Span: {(self.orders['order_date'].max() - self.orders['order_date'].min()).days} days")
        report.append("")

        report.append("4. DEMAND DISTRIBUTION")
        report.append("-" * 40)
        if hasattr(self, 'product_summary'):
            report.append(f"Total unique products with demand: {len(self.product_summary)}")
            report.append(f"Mean daily demand per product: {self.product_summary['avg_daily_demand'].mean():.2f}")
            report.append(f"Median daily demand per product: {self.product_summary['avg_daily_demand'].median():.2f}")
            report.append(f"Max daily demand: {self.product_summary['max_daily_demand'].max()}")
            report.append(f"Products with CV > 1 (high variability): {(self.product_summary['cv'] > 1).sum()}")
        report.append("")

        report.append("5. TOP 10 DEPARTMENTS BY DEMAND")
        report.append("-" * 40)
        if hasattr(self, 'department_daily_demand'):
            top_depts = self.department_daily_demand.groupby('department')['total_demand'].sum().nlargest(10)
            for dept, demand in top_depts.items():
                report.append(f"  {dept}: {demand:,}")
        report.append("")

        report.append("6. CLASS IMBALANCE ANALYSIS")
        report.append("-" * 40)
        if hasattr(self, 'order_products_prior'):
            total = len(self.order_products_prior) + len(self.order_products_train)
            reordered = self.order_products_prior['reordered'].sum() + self.order_products_train['reordered'].sum()
            report.append(f"Total items ordered: {total:,}")
            report.append(f"Reordered items: {int(reordered):,} ({reordered/total*100:.1f}%)")
            report.append(f"First-time items: {int(total-reordered):,} ({(total-reordered)/total*100:.1f}%)")
            imbalance_ratio = max(reordered, total-reordered) / min(reordered, total-reordered)
            report.append(f"Imbalance ratio: {imbalance_ratio:.2f}")
            if imbalance_ratio > 1.5:
                report.append("  NOTE: SMOTE recommended for reorder prediction task")

        report_text = "\n".join(report)
        
        with open(os.path.join(self.output_dir, 'data_quality_report.txt'), 'w') as f:
            f.write(report_text)

        logger.info("Data quality report saved!")
        print(report_text)

    def run_full_pipeline(self, sample_fraction=None, n_top_products=500):
        """Run the complete data preprocessing pipeline.
        
        Args:
            sample_fraction: Fraction of users to sample (None = all, 0.1 = 10%)
            n_top_products: Number of top products to select for focused analysis
        """
        logger.info("=" * 60)
        logger.info("STARTING FULL DATA PREPROCESSING PIPELINE")
        logger.info("=" * 60)

        self.load_data(sample_fraction=sample_fraction)
        self.assign_synthetic_dates()
        self.create_daily_demand()
        self.create_department_daily_demand()
        self.create_product_summary()
        self.handle_data_quality()
        self.select_top_products(n_products=n_top_products)
        self.fill_missing_dates()
        self.save_processed_data()
        self.generate_data_quality_report()

        logger.info("=" * 60)
        logger.info("DATA PREPROCESSING PIPELINE COMPLETE!")
        logger.info("=" * 60)


def main():
    """Main entry point for data preprocessing."""
    import argparse
    parser = argparse.ArgumentParser(description='Preprocess Instacart dataset')
    parser.add_argument('--sample', type=float, default=None,
                        help='Fraction of users to sample (e.g., 0.1 for 10%%)')
    parser.add_argument('--top-products', type=int, default=500,
                        help='Number of top products to select')
    args = parser.parse_args()

    preprocessor = InstacartDataPreprocessor()
    preprocessor.run_full_pipeline(
        sample_fraction=args.sample,
        n_top_products=args.top_products
    )


if __name__ == '__main__':
    main()
