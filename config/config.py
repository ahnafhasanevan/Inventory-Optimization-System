import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    """Central configuration for the project."""
    
    # Paths
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATASET_DIR = os.path.join(PROJECT_ROOT, "dataset")
    DATA_PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
    FEATURES_DIR = os.path.join(DATA_PROCESSED_DIR, "features")
    MODELS_DIR = os.path.join(PROJECT_ROOT, "models", "saved")
    LOGS_DIR = os.path.join(PROJECT_ROOT, "logs")
    SQL_DIR = os.path.join(PROJECT_ROOT, "sql")
    
    # Database
    DB_HOST = os.getenv("DB_HOST", "localhost")
    DB_PORT = os.getenv("DB_PORT", "5432")
    DB_NAME = os.getenv("DB_NAME", "inventory_optimization")
    DB_USER = os.getenv("DB_USER", "postgres")
    DB_PASSWORD = os.getenv("DB_PASSWORD", "your_password_here")
    DATABASE_URL = f"postgresql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
    
    # MLflow
    MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    
    # API
    API_HOST = os.getenv("API_HOST", "0.0.0.0")
    API_PORT = int(os.getenv("API_PORT", "8000"))
    
    # Forecasting
    FORECAST_HORIZON = 30  # days
    TRAIN_TEST_SPLIT_RATIO = 0.8
    
    # Optimization defaults
    DEFAULT_SERVICE_LEVEL = 0.95
    DEFAULT_HOLDING_COST_RATE = 0.25
    DEFAULT_STOCKOUT_COST_RATE = 0.50
    DEFAULT_LEAD_TIME_DAYS = 2
    
    # Instacart dataset file names
    AISLES_FILE = "aisles.csv"
    DEPARTMENTS_FILE = "departments.csv"
    PRODUCTS_FILE = "products.csv"
    ORDERS_FILE = "orders.csv"
    ORDER_PRODUCTS_PRIOR_FILE = "order_products__prior.csv"
    ORDER_PRODUCTS_TRAIN_FILE = "order_products__train.csv"
