-- ============================================================
-- Database Schema for AI-Powered Inventory Optimization System
-- Dataset: Instacart Market Basket Analysis
-- ============================================================

-- Create the database
-- Run this FIRST in psql: CREATE DATABASE inventory_optimization;

-- Connect to the database
-- \c inventory_optimization;

-- Enable UUID extension
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- ============================================================
-- RAW DATA TABLES (Mirror the Instacart CSV structure)
-- ============================================================

CREATE TABLE IF NOT EXISTS aisles (
    aisle_id INTEGER PRIMARY KEY,
    aisle VARCHAR(255) NOT NULL
);

CREATE TABLE IF NOT EXISTS departments (
    department_id INTEGER PRIMARY KEY,
    department VARCHAR(255) NOT NULL
);

CREATE TABLE IF NOT EXISTS products (
    product_id INTEGER PRIMARY KEY,
    product_name VARCHAR(255) NOT NULL,
    aisle_id INTEGER REFERENCES aisles(aisle_id),
    department_id INTEGER REFERENCES departments(department_id)
);

CREATE TABLE IF NOT EXISTS orders (
    order_id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL,
    eval_set VARCHAR(20) NOT NULL,  -- prior, train, test
    order_number INTEGER NOT NULL,
    order_dow INTEGER NOT NULL,  -- 0-6 (day of week)
    order_hour_of_day INTEGER NOT NULL,  -- 0-23
    days_since_prior_order FLOAT,  -- NULL for first orders
    order_date TIMESTAMP  -- Synthetic date assigned during preprocessing
);

CREATE TABLE IF NOT EXISTS order_products (
    order_id INTEGER REFERENCES orders(order_id),
    product_id INTEGER REFERENCES products(product_id),
    add_to_cart_order INTEGER NOT NULL,
    reordered INTEGER NOT NULL DEFAULT 0,  -- 0 or 1
    PRIMARY KEY (order_id, product_id)
);

-- ============================================================
-- PROCESSED DATA TABLES (From our preprocessing pipeline)
-- ============================================================

CREATE TABLE IF NOT EXISTS daily_demand (
    id SERIAL PRIMARY KEY,
    product_id INTEGER REFERENCES products(product_id),
    date DATE NOT NULL,
    demand_quantity INTEGER NOT NULL DEFAULT 0,
    reordered_count INTEGER NOT NULL DEFAULT 0,
    avg_add_to_cart FLOAT,
    UNIQUE(product_id, date)
);

CREATE TABLE IF NOT EXISTS department_daily_demand (
    id SERIAL PRIMARY KEY,
    department_id INTEGER REFERENCES departments(department_id),
    date DATE NOT NULL,
    total_demand INTEGER NOT NULL DEFAULT 0,
    total_reordered INTEGER NOT NULL DEFAULT 0,
    unique_products INTEGER NOT NULL DEFAULT 0,
    UNIQUE(department_id, date)
);

CREATE TABLE IF NOT EXISTS product_summary (
    product_id INTEGER PRIMARY KEY REFERENCES products(product_id),
    total_demand INTEGER NOT NULL,
    avg_daily_demand FLOAT NOT NULL,
    std_daily_demand FLOAT NOT NULL DEFAULT 0,
    max_daily_demand INTEGER NOT NULL,
    min_daily_demand INTEGER NOT NULL DEFAULT 0,
    days_with_demand INTEGER NOT NULL,
    reorder_rate FLOAT NOT NULL DEFAULT 0,
    total_reordered INTEGER NOT NULL DEFAULT 0,
    cv FLOAT NOT NULL DEFAULT 0  -- Coefficient of Variation
);

-- ============================================================
-- FORECAST TABLES
-- ============================================================

CREATE TABLE IF NOT EXISTS forecasts (
    id SERIAL PRIMARY KEY,
    product_id INTEGER REFERENCES products(product_id),
    model_name VARCHAR(100) NOT NULL,
    forecast_date DATE NOT NULL,
    predicted_demand FLOAT NOT NULL,
    lower_bound FLOAT,
    upper_bound FLOAT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    mlflow_run_id VARCHAR(100),
    UNIQUE(product_id, model_name, forecast_date)
);

CREATE TABLE IF NOT EXISTS model_metrics (
    id SERIAL PRIMARY KEY,
    model_name VARCHAR(100) NOT NULL,
    product_id INTEGER REFERENCES products(product_id),
    mae FLOAT,
    rmse FLOAT,
    mape FLOAT,
    mpe FLOAT,
    r2 FLOAT,
    training_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    mlflow_run_id VARCHAR(100),
    hyperparams JSONB,
    UNIQUE(model_name, product_id, training_date)
);

-- ============================================================
-- INVENTORY & OPTIMIZATION TABLES
-- ============================================================

CREATE TABLE IF NOT EXISTS inventory_levels (
    id SERIAL PRIMARY KEY,
    product_id INTEGER REFERENCES products(product_id),
    current_stock INTEGER NOT NULL DEFAULT 0,
    reorder_point FLOAT NOT NULL DEFAULT 0,
    safety_stock FLOAT NOT NULL DEFAULT 0,
    eoq FLOAT NOT NULL DEFAULT 0,  -- Economic Order Quantity
    lead_time_days INTEGER NOT NULL DEFAULT 2,
    holding_cost_rate FLOAT NOT NULL DEFAULT 0.25,
    stockout_cost_rate FLOAT NOT NULL DEFAULT 0.50,
    unit_cost FLOAT NOT NULL DEFAULT 1.0,
    service_level FLOAT NOT NULL DEFAULT 0.95,
    last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(product_id)
);

CREATE TABLE IF NOT EXISTS recommendations (
    id SERIAL PRIMARY KEY,
    product_id INTEGER REFERENCES products(product_id),
    recommendation_type VARCHAR(50) NOT NULL,  -- reorder, stock_reduction, safety_stock_adjust
    recommended_quantity INTEGER NOT NULL,
    current_stock INTEGER NOT NULL,
    expected_demand_next_period FLOAT NOT NULL,
    stockout_risk FLOAT,  -- probability of stockout
    cost_impact FLOAT,  -- projected cost change
    priority VARCHAR(20) NOT NULL DEFAULT 'medium',  -- high, medium, low
    reason TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    is_active BOOLEAN DEFAULT TRUE
);

-- ============================================================
-- SCENARIO SIMULATION TABLES
-- ============================================================

CREATE TABLE IF NOT EXISTS simulations (
    id SERIAL PRIMARY KEY,
    simulation_name VARCHAR(255) NOT NULL,
    simulation_type VARCHAR(50) NOT NULL,  -- demand_change, lead_time_change, budget_constraint
    parameters JSONB NOT NULL,
    results JSONB,
    total_cost FLOAT,
    service_level_achieved FLOAT,
    stockout_count INTEGER,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- ============================================================
-- MONITORING TABLES
-- ============================================================

CREATE TABLE IF NOT EXISTS forecast_accuracy_log (
    id SERIAL PRIMARY KEY,
    product_id INTEGER REFERENCES products(product_id),
    model_name VARCHAR(100) NOT NULL,
    forecast_date DATE NOT NULL,
    actual_demand INTEGER,
    predicted_demand FLOAT,
    error FLOAT,
    abs_error FLOAT,
    pct_error FLOAT,
    logged_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS alerts (
    id SERIAL PRIMARY KEY,
    alert_type VARCHAR(50) NOT NULL,  -- stockout_risk, model_degradation, reorder_needed
    product_id INTEGER REFERENCES products(product_id),
    message TEXT NOT NULL,
    severity VARCHAR(20) NOT NULL DEFAULT 'warning',  -- info, warning, critical
    is_resolved BOOLEAN DEFAULT FALSE,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    resolved_at TIMESTAMP
);

-- ============================================================
-- INDEXES for performance
-- ============================================================

CREATE INDEX IF NOT EXISTS idx_orders_user_id ON orders(user_id);
CREATE INDEX IF NOT EXISTS idx_orders_eval_set ON orders(eval_set);
CREATE INDEX IF NOT EXISTS idx_orders_date ON orders(order_date);
CREATE INDEX IF NOT EXISTS idx_order_products_product ON order_products(product_id);
CREATE INDEX IF NOT EXISTS idx_daily_demand_product_date ON daily_demand(product_id, date);
CREATE INDEX IF NOT EXISTS idx_daily_demand_date ON daily_demand(date);
CREATE INDEX IF NOT EXISTS idx_dept_demand_dept_date ON department_daily_demand(department_id, date);
CREATE INDEX IF NOT EXISTS idx_forecasts_product ON forecasts(product_id);
CREATE INDEX IF NOT EXISTS idx_forecasts_model_date ON forecasts(model_name, forecast_date);
CREATE INDEX IF NOT EXISTS idx_inventory_product ON inventory_levels(product_id);
CREATE INDEX IF NOT EXISTS idx_recommendations_product ON recommendations(product_id);
CREATE INDEX IF NOT EXISTS idx_recommendations_active ON recommendations(is_active);
CREATE INDEX IF NOT EXISTS idx_accuracy_log_product ON forecast_accuracy_log(product_id);
CREATE INDEX IF NOT EXISTS idx_alerts_type ON alerts(alert_type);
CREATE INDEX IF NOT EXISTS idx_alerts_resolved ON alerts(is_resolved);

-- ============================================================
-- USEFUL VIEWS
-- ============================================================

-- View: Current inventory status with product details
CREATE OR REPLACE VIEW v_inventory_status AS
SELECT 
    p.product_id,
    p.product_name,
    d.department,
    il.current_stock,
    il.reorder_point,
    il.safety_stock,
    il.eoq,
    il.lead_time_days,
    il.service_level,
    ps.avg_daily_demand,
    ps.std_daily_demand,
    CASE 
        WHEN il.current_stock <= il.safety_stock THEN 'CRITICAL'
        WHEN il.current_stock <= il.reorder_point THEN 'REORDER_NEEDED'
        ELSE 'OK'
    END AS stock_status
FROM inventory_levels il
JOIN products p ON il.product_id = p.product_id
JOIN departments d ON p.department_id = d.department_id
LEFT JOIN product_summary ps ON il.product_id = ps.product_id;

-- View: Active recommendations summary
CREATE OR REPLACE VIEW v_active_recommendations AS
SELECT 
    r.id,
    p.product_name,
    d.department,
    r.recommendation_type,
    r.recommended_quantity,
    r.current_stock,
    r.expected_demand_next_period,
    r.stockout_risk,
    r.cost_impact,
    r.priority,
    r.created_at
FROM recommendations r
JOIN products p ON r.product_id = p.product_id
JOIN departments d ON p.department_id = d.department_id
WHERE r.is_active = TRUE
ORDER BY 
    CASE r.priority 
        WHEN 'critical' THEN 1 
        WHEN 'high' THEN 2 
        WHEN 'medium' THEN 3 
        ELSE 4 
    END,
    r.stockout_risk DESC NULLS LAST;
