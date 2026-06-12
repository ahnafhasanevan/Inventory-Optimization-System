"""
Database loader module - loads processed Instacart data into PostgreSQL.

Prerequisites:
1. PostgreSQL must be installed and running
2. Database 'inventory_optimization' must be created
3. Schema must be applied (sql/schema.sql)
"""

import os
import sys
import logging
import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config.config import Config

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class DatabaseLoader:
    """Loads processed Instacart data into PostgreSQL database."""

    def __init__(self, database_url=None):
        self.database_url = database_url or Config.DATABASE_URL
        self.engine = None

    def connect(self):
        """Create database connection."""
        try:
            self.engine = create_engine(self.database_url)
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            logger.info("Database connection successful!")
            return True
        except SQLAlchemyError as e:
            logger.error(f"Database connection failed: {e}")
            logger.info("Make sure PostgreSQL is running and the database exists.")
            logger.info("Run: createdb inventory_optimization")
            logger.info("Then run: psql -d inventory_optimization -f sql/schema.sql")
            return False

    def apply_schema(self, schema_path=None):
        """Apply the database schema from SQL file."""
        schema_path = schema_path or os.path.join(Config.SQL_DIR, 'schema.sql')
        
        if not os.path.exists(schema_path):
            logger.error(f"Schema file not found: {schema_path}")
            return False

        try:
            with open(schema_path, 'r') as f:
                schema_sql = f.read()
            
            with self.engine.connect() as conn:
                # Execute each statement separately
                statements = [s.strip() for s in schema_sql.split(';') if s.strip() and not s.strip().startswith('--')]
                for stmt in statements:
                    try:
                        conn.execute(text(stmt))
                        conn.commit()
                    except Exception as e:
                        # Some statements may fail if already exists, that's OK
                        if 'already exists' not in str(e).lower():
                            logger.warning(f"Statement warning: {str(e)[:100]}")
                        conn.rollback()
            
            logger.info("Database schema applied successfully!")
            return True
        except Exception as e:
            logger.error(f"Failed to apply schema: {e}")
            return False

    def _truncate_tables(self, table_names):
        """Truncate tables with CASCADE to handle foreign key dependencies."""
        with self.engine.connect() as conn:
            for table in table_names:
                try:
                    conn.execute(text(f"TRUNCATE TABLE {table} CASCADE"))
                    conn.commit()
                    logger.info(f"Truncated table '{table}'")
                except Exception:
                    pass  # Table may not exist yet

    def load_raw_data(self, dataset_dir=None, sample_rows=None):
        """Load raw Instacart CSV files into database tables."""
        dataset_dir = dataset_dir or Config.DATASET_DIR

        tables_config = {
            'aisles': {'file': Config.AISLES_FILE, 'dtype': {'aisle_id': int}},
            'departments': {'file': Config.DEPARTMENTS_FILE, 'dtype': {'department_id': int}},
            'products': {'file': Config.PRODUCTS_FILE, 'dtype': {'product_id': int, 'aisle_id': int, 'department_id': int}},
        }

        # Truncate all tables first to avoid foreign key conflicts
        all_tables = list(tables_config.keys()) + ['orders', 'order_products_prior', 'order_products_train']
        self._truncate_tables(all_tables)

        for table_name, config in tables_config.items():
            file_path = os.path.join(dataset_dir, config['file'])
            if os.path.exists(file_path):
                df = pd.read_csv(file_path)
                df.to_sql(table_name, self.engine, if_exists='append', index=False, dtype=config.get('sql_dtype'))
                logger.info(f"Loaded {len(df)} rows into '{table_name}'")
            else:
                logger.warning(f"File not found: {file_path}")

        # Load orders (potentially with row limit)
        orders_file = os.path.join(dataset_dir, Config.ORDERS_FILE)
        if os.path.exists(orders_file):
            nrows = sample_rows or None
            df_orders = pd.read_csv(orders_file, nrows=nrows)
            df_orders.to_sql('orders', self.engine, if_exists='append', index=False)
            logger.info(f"Loaded {len(df_orders)} rows into 'orders'")

        # Load order_products in chunks
        for file_key, table_name in [
            (Config.ORDER_PRODUCTS_PRIOR_FILE, 'order_products_prior'),
            (Config.ORDER_PRODUCTS_TRAIN_FILE, 'order_products_train')
        ]:
            file_path = os.path.join(dataset_dir, file_key)
            if os.path.exists(file_path):
                logger.info(f"Loading {table_name}...")
                chunks = pd.read_csv(file_path, chunksize=100000)
                for i, chunk in enumerate(chunks):
                    chunk.to_sql(table_name, self.engine, if_exists='append', index=False)
                logger.info(f"Loaded {table_name}")

    def _get_table_columns(self, table_name):
        """Get column names for a database table."""
        try:
            from sqlalchemy import inspect
            inspector = inspect(self.engine)
            columns = [col['name'] for col in inspector.get_columns(table_name)]
            return columns
        except Exception:
            return None

    def _filter_df_to_table(self, df, table_name):
        """Filter DataFrame to only include columns that exist in the table."""
        table_cols = self._get_table_columns(table_name)
        if table_cols is None:
            return df
        matching_cols = [col for col in df.columns if col in table_cols]
        if len(matching_cols) < len(df.columns):
            dropped = set(df.columns) - set(matching_cols)
            logger.info(f"Dropped columns not in '{table_name}' schema: {dropped}")
        return df[matching_cols]

    def load_processed_data(self, processed_dir=None):
        """Load processed data files into database tables."""
        processed_dir = processed_dir or Config.DATA_PROCESSED_DIR

        files_to_tables = {
            'top_products_daily_demand.csv': 'daily_demand',
            'department_daily_demand.csv': 'department_daily_demand',
            'top_products_summary.csv': 'product_summary',
        }

        for filename, table_name in files_to_tables.items():
            file_path = os.path.join(processed_dir, filename)
            if os.path.exists(file_path):
                df = pd.read_csv(file_path)
                # Ensure date columns are properly formatted
                date_cols = [col for col in df.columns if 'date' in col.lower()]
                for col in date_cols:
                    df[col] = pd.to_datetime(df[col])

                # Filter to only columns that exist in the schema
                df = self._filter_df_to_table(df, table_name)

                self._truncate_tables([table_name])
                df.to_sql(table_name, self.engine, if_exists='append', index=False)
                logger.info(f"Loaded {len(df)} rows into '{table_name}'")
            else:
                logger.warning(f"File not found: {file_path}")

    def initialize_inventory(self, processed_dir=None):
        """Initialize inventory levels from product summary data."""
        processed_dir = processed_dir or Config.DATA_PROCESSED_DIR
        summary_file = os.path.join(processed_dir, 'top_products_summary.csv')
        
        if not os.path.exists(summary_file):
            logger.error(f"Product summary not found: {summary_file}")
            return

        df = pd.read_csv(summary_file)
        
        # Create inventory records with calculated values
        inventory = pd.DataFrame({
            'product_id': df['product_id'],
            'current_stock': (df['avg_daily_demand'] * 7).astype(int),  # 1 week of stock
            'reorder_point': (df['avg_daily_demand'] * Config.DEFAULT_LEAD_TIME_DAYS + 
                            1.96 * df['std_daily_demand'] * np.sqrt(Config.DEFAULT_LEAD_TIME_DAYS)).fillna(0),
            'safety_stock': (1.96 * df['std_daily_demand'] * np.sqrt(Config.DEFAULT_LEAD_TIME_DAYS)).fillna(0),
            'eoq': np.sqrt(2 * df['avg_daily_demand'] * 50 / (Config.DEFAULT_HOLDING_COST_RATE * df['avg_daily_demand'].clip(lower=0.01))).fillna(0),
            'lead_time_days': Config.DEFAULT_LEAD_TIME_DAYS,
            'holding_cost_rate': Config.DEFAULT_HOLDING_COST_RATE,
            'stockout_cost_rate': Config.DEFAULT_STOCKOUT_COST_RATE,
            'unit_cost': np.random.uniform(1.0, 10.0, len(df)).round(2),
            'service_level': Config.DEFAULT_SERVICE_LEVEL,
        })

        self._truncate_tables(['inventory_levels'])
        inventory.to_sql('inventory_levels', self.engine, if_exists='append', index=False)
        logger.info(f"Initialized inventory for {len(inventory)} products")

    def close(self):
        """Close database connection."""
        if self.engine:
            self.engine.dispose()
            logger.info("Database connection closed")


def main():
    """Main entry point for database loading."""
    import argparse
    import numpy as np
    
    parser = argparse.ArgumentParser(description='Load data into PostgreSQL')
    parser.add_argument('--schema-only', action='store_true', help='Only apply schema')
    parser.add_argument('--raw-data', action='store_true', help='Load raw CSV data')
    parser.add_argument('--processed-data', action='store_true', help='Load processed data')
    parser.add_argument('--init-inventory', action='store_true', help='Initialize inventory')
    parser.add_argument('--all', action='store_true', help='Run all loading steps')
    parser.add_argument('--sample-rows', type=int, default=None, help='Limit rows for orders')
    args = parser.parse_args()

    loader = DatabaseLoader()
    
    if not loader.connect():
        sys.exit(1)

    if args.schema_only or args.all:
        loader.apply_schema()

    if args.raw_data or args.all:
        loader.load_raw_data(sample_rows=args.sample_rows)

    if args.processed_data or args.all:
        loader.load_processed_data()

    if args.init_inventory or args.all:
        loader.initialize_inventory()

    loader.close()
    logger.info("Database loading complete!")


if __name__ == '__main__':
    main()
