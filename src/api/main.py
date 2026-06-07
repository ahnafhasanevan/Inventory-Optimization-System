"""
FastAPI Application for Inventory Optimization System.

Endpoints:
- POST /predict: Forecast demand for a product
- GET /recommendations: Get reorder suggestions
- POST /simulate: Run what-if scenarios
- GET /metrics: Get model performance metrics
- GET /inventory: Get current inventory status
- GET /products: List products
"""

import os
import sys
import logging
from datetime import datetime
from typing import Optional, List
import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config.config import Config
from src.models.baseline import BaselineForecaster, calculate_metrics
from src.optimization.optimizer import InventoryOptimizer
from src.optimization.simulator import ScenarioSimulator

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Inventory Optimization API",
    description="AI-Powered Inventory Optimization and Demand Forecasting System",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load data at startup
PRODUCT_SUMMARY = None
OPTIMIZATION_RESULTS = None
BASELINE_FORECASTS = None
RECOMMENDATIONS = None


@app.on_event("startup")
async def startup_event():
    """Load data on startup."""
    global PRODUCT_SUMMARY, OPTIMIZATION_RESULTS, BASELINE_FORECASTS, RECOMMENDATIONS
    
    logger.info("Loading data...")
    
    try:
        PRODUCT_SUMMARY = pd.read_csv(os.path.join(Config.DATA_PROCESSED_DIR, 'top_products_summary.csv'))
        logger.info("Loaded product summary: %d products", len(PRODUCT_SUMMARY))
    except Exception as e:
        logger.warning("Could not load product summary: %s", str(e))
    
    try:
        OPTIMIZATION_RESULTS = pd.read_csv(os.path.join(Config.DATA_PROCESSED_DIR, 'inventory_optimization.csv'))
        logger.info("Loaded optimization results: %d products", len(OPTIMIZATION_RESULTS))
    except Exception as e:
        logger.warning("Could not load optimization results: %s", str(e))
    
    try:
        BASELINE_FORECASTS = pd.read_csv(os.path.join(Config.DATA_PROCESSED_DIR, 'baseline_forecasts.csv'))
        logger.info("Loaded baseline forecasts: %d records", len(BASELINE_FORECASTS))
    except Exception as e:
        logger.warning("Could not load baseline forecasts: %s", str(e))
    
    try:
        RECOMMENDATIONS = pd.read_csv(os.path.join(Config.DATA_PROCESSED_DIR, 'recommendations.csv'))
        logger.info("Loaded recommendations: %d records", len(RECOMMENDATIONS))
    except Exception as e:
        logger.warning("Could not load recommendations: %s", str(e))


# ============ Pydantic Models ============

class ForecastRequest(BaseModel):
    """Request model for forecasting."""
    product_id: int = Field(..., description="Product ID")
    horizon: int = Field(default=30, ge=1, le=90, description="Forecast horizon in days")
    model: str = Field(default="SMA_7", description="Model to use (SMA_7, SMA_14, SMA_30)")


class ForecastResponse(BaseModel):
    """Response model for forecasting."""
    product_id: int
    product_name: str
    model: str
    forecast: List[dict]
    summary: dict


class SimulationRequest(BaseModel):
    """Request model for scenario simulation."""
    scenario_type: str = Field(..., description="Type: demand_change, lead_time_change, service_level_change")
    parameter: float = Field(..., description="Parameter value (e.g., 0.2 for +20% demand, 5 for 5 days lead time)")


class SimulationResponse(BaseModel):
    """Response model for scenario simulation."""
    scenario: str
    parameter: float
    n_products: int
    summary: dict
    top_affected: List[dict]


class ProductResponse(BaseModel):
    """Response model for product info."""
    product_id: int
    product_name: str
    department: str
    avg_daily_demand: float
    std_daily_demand: float
    total_demand: int


class RecommendationResponse(BaseModel):
    """Response model for recommendations."""
    product_id: int
    product_name: str
    recommendation_type: str
    recommended_quantity: int
    current_stock: int
    reorder_point: float
    safety_stock: float
    stockout_risk: float
    priority: str
    reason: str


# ============ API Endpoints ============

@app.get("/", tags=["Root"])
async def root():
    """Root endpoint - API info."""
    return {
        "name": "Inventory Optimization API",
        "version": "1.0.0",
        "description": "AI-Powered Inventory Optimization and Demand Forecasting System",
        "endpoints": {
            "/docs": "API documentation (Swagger UI)",
            "/redoc": "API documentation (ReDoc)",
            "/products": "List all products",
            "/predict": "Forecast demand for a product",
            "/recommendations": "Get reorder suggestions",
            "/simulate": "Run what-if scenarios",
            "/metrics": "Get model performance metrics",
            "/inventory": "Get inventory status"
        }
    }


@app.get("/products", response_model=List[ProductResponse], tags=["Products"])
async def get_products(
    limit: int = Query(default=50, ge=1, le=500, description="Number of products to return"),
    department: Optional[str] = Query(default=None, description="Filter by department"),
    sort_by: str = Query(default="total_demand", description="Sort field")
):
    """Get list of products."""
    if PRODUCT_SUMMARY is None:
        raise HTTPException(status_code=503, detail="Product data not loaded")
    
    df = PRODUCT_SUMMARY.copy()
    
    if department:
        df = df[df['department'].str.lower().str.contains(department.lower())]
    
    df = df.sort_values(sort_by, ascending=False).head(limit)
    
    products = []
    for _, row in df.iterrows():
        products.append(ProductResponse(
            product_id=int(row['product_id']),
            product_name=row['product_name'],
            department=row.get('department', 'Unknown'),
            avg_daily_demand=round(float(row['avg_daily_demand']), 2),
            std_daily_demand=round(float(row['std_daily_demand']), 2),
            total_demand=int(row['total_demand'])
        ))
    
    return products


@app.get("/products/{product_id}", tags=["Products"])
async def get_product(product_id: int):
    """Get detailed info for a specific product."""
    if PRODUCT_SUMMARY is None:
        raise HTTPException(status_code=503, detail="Product data not loaded")
    
    product = PRODUCT_SUMMARY[PRODUCT_SUMMARY['product_id'] == product_id]
    if product.empty:
        raise HTTPException(status_code=404, detail="Product not found")
    
    row = product.iloc[0]
    return {
        "product_id": int(row['product_id']),
        "product_name": row['product_name'],
        "department": row.get('department', 'Unknown'),
        "aisle": row.get('aisle', 'Unknown'),
        "avg_daily_demand": round(float(row['avg_daily_demand']), 2),
        "std_daily_demand": round(float(row['std_daily_demand']), 2),
        "total_demand": int(row['total_demand']),
        "max_daily_demand": int(row['max_daily_demand']),
        "days_with_demand": int(row['days_with_demand']),
        "reorder_rate": round(float(row['reorder_rate']), 4),
        "cv": round(float(row['cv']), 4)
    }


@app.post("/predict", response_model=ForecastResponse, tags=["Forecasting"])
async def predict(request: ForecastRequest):
    """Generate demand forecast for a product."""
    if PRODUCT_SUMMARY is None:
        raise HTTPException(status_code=503, detail="Product data not loaded")
    
    product = PRODUCT_SUMMARY[PRODUCT_SUMMARY['product_id'] == request.product_id]
    if product.empty:
        raise HTTPException(status_code=404, detail="Product not found")
    
    product_name = product.iloc[0]['product_name']
    
    # Load daily demand for this product
    demand_path = os.path.join(Config.DATA_PROCESSED_DIR, 'top_products_daily_demand.csv')
    demand_df = pd.read_csv(demand_path, parse_dates=['date'])
    product_demand = demand_df[demand_df['product_id'] == request.product_id].copy()
    
    if product_demand.empty:
        raise HTTPException(status_code=404, detail="No demand data for product")
    
    ts = product_demand.set_index('date')['demand_quantity'].sort_index()
    ts = ts.asfreq('D', fill_value=0)
    
    # Parse model name
    window = int(request.model.split('_')[1]) if '_' in request.model else 7
    
    # Generate forecast
    forecaster = BaselineForecaster(window=window)
    forecast = forecaster.forecast(ts, horizon=request.horizon)
    
    forecast_list = []
    for _, row in forecast.iterrows():
        forecast_list.append({
            "date": row['forecast_date'].strftime('%Y-%m-%d'),
            "predicted_demand": round(float(row['predicted_demand']), 2),
            "lower_bound": round(float(row['lower_bound']), 2),
            "upper_bound": round(float(row['upper_bound']), 2)
        })
    
    return ForecastResponse(
        product_id=request.product_id,
        product_name=product_name,
        model=request.model,
        forecast=forecast_list,
        summary={
            "avg_predicted_demand": round(forecast['predicted_demand'].mean(), 2),
            "total_predicted_demand": round(forecast['predicted_demand'].sum(), 2),
            "horizon_days": request.horizon
        }
    )


@app.get("/recommendations", response_model=List[RecommendationResponse], tags=["Recommendations"])
async def get_recommendations(
    priority: Optional[str] = Query(default=None, description="Filter by priority (critical, high, medium, low)"),
    recommendation_type: Optional[str] = Query(default=None, description="Filter by type (URGENT_REORDER, REORDER, STOCK_REDUCTION, OK)"),
    limit: int = Query(default=50, ge=1, le=500)
):
    """Get inventory recommendations."""
    if RECOMMENDATIONS is None:
        raise HTTPException(status_code=503, detail="Recommendations not loaded")
    
    df = RECOMMENDATIONS.copy()
    
    if priority:
        df = df[df['priority'].str.lower() == priority.lower()]
    
    if recommendation_type:
        df = df[df['recommendation_type'] == recommendation_type]
    
    df = df.head(limit)
    
    recs = []
    for _, row in df.iterrows():
        recs.append(RecommendationResponse(
            product_id=int(row['product_id']),
            product_name=row['product_name'],
            recommendation_type=row['recommendation_type'],
            recommended_quantity=int(row['recommended_quantity']),
            current_stock=int(row['current_stock']),
            reorder_point=float(row['reorder_point']),
            safety_stock=float(row['safety_stock']),
            stockout_risk=float(row['stockout_risk']),
            priority=row['priority'],
            reason=row['reason']
        ))
    
    return recs


@app.post("/simulate", response_model=SimulationResponse, tags=["Simulation"])
async def simulate(request: SimulationRequest):
    """Run what-if scenario simulation."""
    if OPTIMIZATION_RESULTS is None:
        raise HTTPException(status_code=503, detail="Optimization data not loaded")
    
    simulator = ScenarioSimulator()
    simulator.products = OPTIMIZATION_RESULTS
    
    if request.scenario_type == "demand_change":
        result = simulator.simulate_demand_change(request.parameter)
        summary = {
            "avg_stockout_risk": round(result['stockout_risk'].mean(), 4),
            "avg_cost_change_pct": round(result['cost_change_pct'].mean(), 2),
            "products_high_risk": int((result['stockout_risk'] > 0.5).sum())
        }
    elif request.scenario_type == "lead_time_change":
        result = simulator.simulate_lead_time_change(int(request.parameter))
        summary = {
            "avg_stockout_risk": round(result['stockout_risk'].mean(), 4),
            "total_additional_stock_needed": round(result['additional_stock_needed'].sum(), 0)
        }
    elif request.scenario_type == "service_level_change":
        result = simulator.simulate_service_level_change(request.parameter)
        summary = {
            "avg_holding_cost_increase_pct": round(result['holding_cost_increase_pct'].mean(), 2),
            "total_additional_inventory_value": round(result['additional_inventory_value'].sum(), 2)
        }
    else:
        raise HTTPException(status_code=400, detail="Invalid scenario_type")
    
    # Get top 10 affected products
    top_affected = []
    if 'stockout_risk' in result.columns:
        top = result.nlargest(10, 'stockout_risk')
        for _, row in top.iterrows():
            top_affected.append({
                "product_id": int(row['product_id']),
                "product_name": row['product_name'],
                "stockout_risk": round(float(row['stockout_risk']), 4)
            })
    
    return SimulationResponse(
        scenario=request.scenario_type,
        parameter=request.parameter,
        n_products=len(result),
        summary=summary,
        top_affected=top_affected
    )


@app.get("/metrics", tags=["Metrics"])
async def get_metrics():
    """Get model performance metrics."""
    metrics_path = os.path.join(Config.DATA_PROCESSED_DIR, 'baseline_results.csv')
    
    if not os.path.exists(metrics_path):
        raise HTTPException(status_code=404, detail="Metrics not found")
    
    df = pd.read_csv(metrics_path)
    
    # Aggregate by model
    model_metrics = df.groupby('model').agg({
        'MAE': ['mean', 'std'],
        'RMSE': ['mean', 'std'],
        'MAPE': ['mean', 'std'],
        'R2': ['mean', 'std']
    }).round(4)
    
    metrics = {}
    for model in df['model'].unique():
        model_data = df[df['model'] == model]
        metrics[model] = {
            'avg_mae': round(float(model_data['MAE'].mean()), 4),
            'avg_rmse': round(float(model_data['RMSE'].mean()), 4),
            'avg_mape': round(float(model_data['MAPE'].mean()), 2),
            'avg_r2': round(float(model_data['R2'].mean()), 4),
            'n_products': int(len(model_data))
        }
    
    return {
        "models": metrics,
        "baseline_mape": round(float(df['MAPE'].mean()), 2),
        "best_model": min(metrics.items(), key=lambda x: x[1]['avg_mape'])[0]
    }


@app.get("/inventory", tags=["Inventory"])
async def get_inventory(
    status: Optional[str] = Query(default=None, description="Filter: critical, reorder_needed, ok"),
    limit: int = Query(default=50, ge=1, le=500)
):
    """Get current inventory status."""
    if OPTIMIZATION_RESULTS is None:
        raise HTTPException(status_code=503, detail="Inventory data not loaded")
    
    df = OPTIMIZATION_RESULTS.copy()
    
    # Determine status
    def get_status(row):
        if row['current_stock'] <= row['safety_stock']:
            return 'critical'
        elif row['current_stock'] <= row['reorder_point']:
            return 'reorder_needed'
        else:
            return 'ok'
    
    df['status'] = df.apply(get_status, axis=1)
    
    if status:
        df = df[df['status'] == status.lower()]
    
    df = df.head(limit)
    
    inventory = []
    for _, row in df.iterrows():
        inventory.append({
            "product_id": int(row['product_id']),
            "product_name": row['product_name'],
            "current_stock": int(row['current_stock']),
            "safety_stock": round(float(row['safety_stock']), 2),
            "reorder_point": round(float(row['reorder_point']), 2),
            "eoq": round(float(row['eoq']), 2),
            "avg_daily_demand": round(float(row['avg_daily_demand']), 2),
            "days_until_stockout": row.get('days_until_stockout'),
            "stockout_risk": round(float(row['stockout_risk']), 4),
            "status": row['status']
        })
    
    return {
        "total_products": len(OPTIMIZATION_RESULTS),
        "critical": int((OPTIMIZATION_RESULTS.apply(get_status, axis=1) == 'critical').sum()),
        "reorder_needed": int((OPTIMIZATION_RESULTS.apply(get_status, axis=1) == 'reorder_needed').sum()),
        "ok": int((OPTIMIZATION_RESULTS.apply(get_status, axis=1) == 'ok').sum()),
        "inventory": inventory
    }


@app.get("/health", tags=["System"])
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "data_loaded": {
            "products": PRODUCT_SUMMARY is not None,
            "optimization": OPTIMIZATION_RESULTS is not None,
            "forecasts": BASELINE_FORECASTS is not None,
            "recommendations": RECOMMENDATIONS is not None
        }
    }


def main():
    """Run the FastAPI server."""
    import uvicorn
    uvicorn.run(
        "src.api.main:app",
        host=Config.API_HOST,
        port=Config.API_PORT,
        reload=True
    )


if __name__ == "__main__":
    main()
