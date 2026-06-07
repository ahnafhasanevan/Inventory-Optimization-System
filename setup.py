"""
Automated Setup Script for Inventory Optimization System.

Handles:
1. Environment setup (.env creation)
2. PostgreSQL database creation and schema application
3. Data preprocessing
4. Feature engineering
5. Baseline forecasting
6. Model training
7. Optimization
8. Testing

Usage:
    python setup.py --full          # Run complete setup
    python setup.py --quick         # Quick setup (skip heavy steps)
    python setup.py --db-only       # Only setup database
    python setup.py --no-db         # Skip database setup
"""

import os
import sys
import subprocess
import logging
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def run_command(cmd, description, cwd=None):
    """Run a shell command and report status."""
    logger.info('Running: %s', description)
    logger.info('Command: %s', cmd)
    
    try:
        result = subprocess.run(
            cmd, 
            shell=True, 
            cwd=cwd or str(project_root),
            capture_output=True, 
            text=True,
            timeout=600
        )
        
        if result.returncode == 0:
            logger.info('✓ %s - SUCCESS', description)
            return True
        else:
            logger.error('✗ %s - FAILED', description)
            logger.error('Error: %s', result.stderr[:500])
            return False
    except subprocess.TimeoutExpired:
        logger.error('✗ %s - TIMEOUT (>10 minutes)', description)
        return False
    except Exception as e:
        logger.error('✗ %s - ERROR: %s', description, str(e))
        return False


def create_env_file():
    """Create .env file from example."""
    env_path = project_root / '.env'
    env_example = project_root / '.env.example'
    
    if env_path.exists():
        logger.info('.env file already exists, skipping')
        return True
    
    if not env_example.exists():
        logger.warning('.env.example not found, creating default .env')
        default_env = """# Database Configuration
DB_HOST=localhost
DB_PORT=5432
DB_NAME=inventory_optimization
DB_USER=postgres
DB_PASSWORD=postgres

# MLflow
MLFLOW_TRACKING_URI=http://localhost:5000

# API
API_HOST=0.0.0.0
API_PORT=8000
"""
        env_path.write_text(default_env)
        logger.info('Created default .env file')
        return True
    
    # Copy example to .env
    env_path.write_text(env_example.read_text())
    logger.info('Created .env file from .env.example')
    logger.info('⚠️  Please edit .env with your PostgreSQL password!')
    return True


def setup_postgresql():
    """Setup PostgreSQL database."""
    logger.info('='*60)
    logger.info('POSTGRESQL SETUP')
    logger.info('='*60)
    
    # Check if PostgreSQL is installed
    result = subprocess.run('psql --version', shell=True, capture_output=True, text=True)
    if result.returncode != 0:
        logger.error('PostgreSQL is not installed or not in PATH')
        logger.info('Please install PostgreSQL from: https://www.postgresql.org/download/')
        return False
    
    logger.info('PostgreSQL found: %s', result.stdout.strip())
    
    # Create database
    logger.info('Creating database: inventory_optimization')
    result = subprocess.run(
        'createdb inventory_optimization',
        shell=True,
        capture_output=True,
        text=True
    )
    
    if result.returncode != 0:
        if 'already exists' in result.stderr:
            logger.info('Database already exists, continuing...')
        else:
            logger.warning('Could not create database: %s', result.stderr[:200])
            logger.info('You may need to create it manually: createdb inventory_optimization')
    
    # Apply schema
    schema_path = project_root / 'sql' / 'schema.sql'
    if schema_path.exists():
        logger.info('Applying schema...')
        result = subprocess.run(
            f'psql -d inventory_optimization -f "{schema_path}"',
            shell=True,
            capture_output=True,
            text=True
        )
        
        if result.returncode == 0:
            logger.info('✓ Schema applied successfully')
        else:
            logger.warning('Schema application had warnings (may be OK if tables exist)')
    else:
        logger.error('Schema file not found: %s', schema_path)
        return False
    
    return True


def setup_data():
    """Setup data preprocessing and feature engineering."""
    logger.info('='*60)
    logger.info('DATA SETUP')
    logger.info('='*60)
    
    # Step 1: Preprocessing
    success = run_command(
        'python src/data_preprocessing/preprocess.py --sample 0.1 --top-products 200',
        'Data Preprocessing'
    )
    if not success:
        return False
    
    # Step 2: DVC add
    run_command('dvc add data/processed/', 'DVC: Track processed data')
    
    # Step 3: Feature engineering
    success = run_command(
        'python src/feature_engineering/features.py',
        'Feature Engineering'
    )
    if not success:
        return False
    
    # Step 4: DVC add again
    run_command('dvc add data/processed/', 'DVC: Track features')
    
    return True


def setup_models():
    """Setup baseline and advanced models."""
    logger.info('='*60)
    logger.info('MODEL SETUP')
    logger.info('='*60)
    
    # Step 1: Baseline
    success = run_command(
        'python src/models/baseline.py --n-products 50',
        'Baseline Forecasting'
    )
    if not success:
        return False
    
    # Step 2: Advanced models (XGBoost only for speed)
    success = run_command(
        'python src/models/train_models.py --skip-prophet',
        'Advanced Model Training (XGBoost)'
    )
    
    # Step 3: DVC add
    run_command('dvc add data/processed/', 'DVC: Track model outputs')
    
    return True


def setup_optimization():
    """Setup inventory optimization."""
    logger.info('='*60)
    logger.info('OPTIMIZATION SETUP')
    logger.info('='*60)
    
    # Step 1: Optimization
    success = run_command(
        'python src/optimization/optimizer.py',
        'Inventory Optimization'
    )
    if not success:
        return False
    
    # Step 2: Scenario simulation
    success = run_command(
        'python src/optimization/simulator.py --demand-change 0.2',
        'Scenario Simulation'
    )
    
    # Step 3: DVC add
    run_command('dvc add data/processed/', 'DVC: Track optimization results')
    
    return True


def run_tests():
    """Run test suite."""
    logger.info('='*60)
    logger.info('TESTING')
    logger.info('='*60)
    
    return run_command(
        'python -m pytest tests/test_all.py -v',
        'Test Suite'
    )


def setup_database_loader():
    """Load data into PostgreSQL."""
    logger.info('='*60)
    logger.info('DATABASE LOADING')
    logger.info('='*60)
    
    return run_command(
        'python src/data_preprocessing/db_loader.py --all',
        'Load data into PostgreSQL'
    )


def main():
    """Main setup orchestrator."""
    import argparse
    parser = argparse.ArgumentParser(description='Setup Inventory Optimization System')
    parser.add_argument('--full', action='store_true', help='Complete setup')
    parser.add_argument('--quick', action='store_true', help='Quick setup (skip heavy steps)')
    parser.add_argument('--db-only', action='store_true', help='Only setup database')
    parser.add_argument('--no-db', action='store_true', help='Skip database setup')
    parser.add_argument('--test-only', action='store_true', help='Only run tests')
    args = parser.parse_args()
    
    logger.info('='*60)
    logger.info('INVENTORY OPTIMIZATION SYSTEM - SETUP')
    logger.info('='*60)
    
    # Create .env
    create_env_file()
    
    if args.test_only:
        run_tests()
        return
    
    if args.db_only:
        setup_postgresql()
        setup_database_loader()
        return
    
    # Database setup
    if not args.no_db:
        db_success = setup_postgresql()
        if not db_success:
            logger.warning('Database setup failed, continuing without database...')
    
    # Data setup
    if not args.quick:
        data_success = setup_data()
        if not data_success:
            logger.error('Data setup failed!')
            return
    
    # Model setup
    if not args.quick:
        model_success = setup_models()
    
    # Optimization setup
    if not args.quick:
        opt_success = setup_optimization()
    
    # Load into database
    if not args.no_db:
        setup_database_loader()
    
    # Run tests
    test_success = run_tests()
    
    # Final summary
    logger.info('='*60)
    logger.info('SETUP COMPLETE!')
    logger.info('='*60)
    logger.info('')
    logger.info('Next steps:')
    logger.info('1. Start the API:    python src/api/main.py')
    logger.info('2. Start Dashboard:  streamlit run src/dashboard/app.py')
    logger.info('3. View API docs:    http://localhost:8000/docs')
    logger.info('4. View Dashboard:   http://localhost:8501')
    logger.info('')
    logger.info('For detailed instructions, see: DIRECTIONS.txt')


if __name__ == '__main__':
    main()
