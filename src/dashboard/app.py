"""
Streamlit Dashboard for Inventory Optimization System.

Tabs:
1. Overview - inventory levels, alerts
2. Forecasts - predictions visualization
3. Recommendations - reorder suggestions
4. Performance - accuracy metrics
5. Simulator - what-if analysis
6. Cost Analysis - projected savings
"""

import os
import sys
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config.config import Config

# Page config
st.set_page_config(
    page_title="Inventory Optimization Dashboard",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header { font-size: 2.5rem; font-weight: bold; color: #1f77b4; }
    .sub-header { font-size: 1.5rem; font-weight: bold; color: #2c3e50; }
    .metric-card { padding: 20px; border-radius: 10px; background: #f8f9fa; }
    .critical { color: #dc3545; font-weight: bold; }
    .warning { color: #ffc107; font-weight: bold; }
    .success { color: #28a745; font-weight: bold; }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data():
    """Load all data files."""
    data = {}
    
    try:
        data['product_summary'] = pd.read_csv(os.path.join(Config.DATA_PROCESSED_DIR, 'top_products_summary.csv'))
    except Exception as e:
        st.error(f"Could not load product summary: {e}")
    
    try:
        data['daily_demand'] = pd.read_csv(os.path.join(Config.DATA_PROCESSED_DIR, 'top_products_daily_demand.csv'), parse_dates=['date'])
    except Exception as e:
        st.error(f"Could not load daily demand: {e}")
    
    try:
        data['dept_demand'] = pd.read_csv(os.path.join(Config.DATA_PROCESSED_DIR, 'department_daily_demand.csv'), parse_dates=['date'])
    except Exception as e:
        st.error(f"Could not load department demand: {e}")
    
    try:
        data['optimization'] = pd.read_csv(os.path.join(Config.DATA_PROCESSED_DIR, 'inventory_optimization.csv'))
    except Exception as e:
        st.error(f"Could not load optimization: {e}")
    
    try:
        data['recommendations'] = pd.read_csv(os.path.join(Config.DATA_PROCESSED_DIR, 'recommendations.csv'))
    except Exception as e:
        st.error(f"Could not load recommendations: {e}")
    
    try:
        data['baseline_results'] = pd.read_csv(os.path.join(Config.DATA_PROCESSED_DIR, 'baseline_results.csv'))
    except Exception as e:
        st.error(f"Could not load baseline results: {e}")
    
    try:
        data['baseline_forecasts'] = pd.read_csv(os.path.join(Config.DATA_PROCESSED_DIR, 'baseline_forecasts.csv'), parse_dates=['forecast_date'])
    except Exception as e:
        st.error(f"Could not load baseline forecasts: {e}")
    
    return data


def main():
    """Main dashboard function."""
    st.markdown('<h1 class="main-header">📦 AI-Powered Inventory Optimization System</h1>', unsafe_allow_html=True)
    st.markdown("### Instacart Market Basket Analysis Dataset")
    
    # Load data
    data = load_data()
    
    # Sidebar
    st.sidebar.header("Dashboard Controls")
    selected_tab = st.sidebar.radio(
        "Select Section",
        ["Overview", "Forecasts", "Recommendations", "Performance", "Simulator", "Cost Analysis"]
    )
    
    # Display selected tab
    if selected_tab == "Overview":
        show_overview(data)
    elif selected_tab == "Forecasts":
        show_forecasts(data)
    elif selected_tab == "Recommendations":
        show_recommendations(data)
    elif selected_tab == "Performance":
        show_performance(data)
    elif selected_tab == "Simulator":
        show_simulator(data)
    elif selected_tab == "Cost Analysis":
        show_cost_analysis(data)


def show_overview(data):
    """Overview tab - inventory levels and alerts."""
    st.markdown('<h2 class="sub-header">📊 Inventory Overview</h2>', unsafe_allow_html=True)
    
    if 'optimization' not in data:
        st.warning("Optimization data not loaded")
        return
    
    opt = data['optimization']
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Products", len(opt))
    with col2:
        critical = (opt['current_stock'] <= opt['safety_stock']).sum()
        st.metric("Critical Stock", int(critical), delta=f"{critical} products")
    with col3:
        reorder = ((opt['current_stock'] > opt['safety_stock']) & (opt['current_stock'] <= opt['reorder_point'])).sum()
        st.metric("Needs Reorder", int(reorder), delta=f"{reorder} products")
    with col4:
        ok = (opt['current_stock'] > opt['reorder_point']).sum()
        st.metric("Healthy Stock", int(ok), delta=f"{ok} products")
    
    st.markdown("---")
    
    # Demand trends
    if 'dept_demand' in data:
        st.subheader("Department Demand Trends")
        dept_demand = data['dept_demand']
        top_depts = dept_demand.groupby('department')['total_demand'].sum().nlargest(5).index
        
        fig = go.Figure()
        for dept in top_depts:
            dept_data = dept_demand[dept_demand['department'] == dept]
            fig.add_trace(go.Scatter(
                x=dept_data['date'],
                y=dept_data['total_demand'],
                mode='lines',
                name=dept
            ))
        fig.update_layout(
            title="Daily Demand by Department",
            xaxis_title="Date",
            yaxis_title="Total Demand",
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Top products
    if 'product_summary' in data:
        st.subheader("Top 10 Products by Demand")
        top10 = data['product_summary'].nlargest(10, 'total_demand')
        fig = px.bar(top10, x='product_name', y='total_demand', 
                    title="Top 10 Products by Total Demand",
                    labels={'product_name': 'Product', 'total_demand': 'Total Demand'})
        fig.update_layout(xaxis_tickangle=-45, height=400)
        st.plotly_chart(fig, use_container_width=True)


def show_forecasts(data):
    """Forecasts tab - predictions visualization."""
    st.markdown('<h2 class="sub-header">📈 Demand Forecasts</h2>', unsafe_allow_html=True)
    
    if 'baseline_forecasts' not in data or 'product_summary' not in data:
        st.warning("Forecast data not loaded")
        return
    
    # Product selector
    products = data['product_summary'].nlargest(50, 'total_demand')
    product_options = [f"{row['product_name']} (ID: {row['product_id']})" for _, row in products.iterrows()]
    selected = st.selectbox("Select Product", product_options)
    
    if selected:
        product_id = int(selected.split("ID: ")[1].replace(")", ""))
        
        # Get forecast
        forecast = data['baseline_forecasts'][data['baseline_forecasts']['product_id'] == product_id]
        
        if not forecast.empty:
            # Get historical demand
            if 'daily_demand' in data:
                historical = data['daily_demand'][data['daily_demand']['product_id'] == product_id].copy()
                historical = historical.sort_values('date').tail(60)
                
                # Create figure
                fig = go.Figure()
                
                # Historical data
                fig.add_trace(go.Scatter(
                    x=historical['date'],
                    y=historical['demand_quantity'],
                    mode='lines+markers',
                    name='Historical',
                    line=dict(color='blue')
                ))
                
                # Forecast
                fig.add_trace(go.Scatter(
                    x=forecast['forecast_date'],
                    y=forecast['predicted_demand'],
                    mode='lines+markers',
                    name='Forecast (SMA_7)',
                    line=dict(color='red')
                ))
                
                # Confidence interval
                fig.add_trace(go.Scatter(
                    x=pd.concat([forecast['forecast_date'], forecast['forecast_date'][::-1]]),
                    y=pd.concat([forecast['upper_bound'], forecast['lower_bound'][::-1]]),
                    fill='toself',
                    fillcolor='rgba(255,0,0,0.1)',
                    line=dict(color='rgba(255,255,255,0)'),
                    name='95% Confidence'
                ))
                
                fig.update_layout(
                    title=f"Forecast: {selected}",
                    xaxis_title="Date",
                    yaxis_title="Demand",
                    height=500
                )
                st.plotly_chart(fig, use_container_width=True)
                
                # Forecast summary
                st.subheader("Forecast Summary")
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Avg Predicted Demand", f"{forecast['predicted_demand'].mean():.2f}")
                with col2:
                    st.metric("Total Predicted (30d)", f"{forecast['predicted_demand'].sum():.0f}")
                with col3:
                    st.metric("Prediction Range", f"{forecast['predicted_demand'].min():.1f} - {forecast['predicted_demand'].max():.1f}")


def show_recommendations(data):
    """Recommendations tab - reorder suggestions."""
    st.markdown('<h2 class="sub-header">💡 Inventory Recommendations</h2>', unsafe_allow_html=True)
    
    if 'recommendations' not in data:
        st.warning("Recommendations data not loaded")
        return
    
    recs = data['recommendations']
    
    # Summary cards
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        urgent = (recs['recommendation_type'] == 'URGENT_REORDER').sum()
        st.metric("Urgent Reorder", int(urgent), delta_color="inverse")
    with col2:
        reorder = (recs['recommendation_type'] == 'REORDER').sum()
        st.metric("Reorder Needed", int(reorder))
    with col3:
        reduce = (recs['recommendation_type'] == 'STOCK_REDUCTION').sum()
        st.metric("Overstocked", int(reduce))
    with col4:
        ok = (recs['recommendation_type'] == 'OK').sum()
        st.metric("Optimal", int(ok))
    
    st.markdown("---")
    
    # Filter by priority
    priority_filter = st.multiselect(
        "Filter by Priority",
        options=['critical', 'high', 'medium', 'low'],
        default=['critical', 'high']
    )
    
    filtered = recs[recs['priority'].isin(priority_filter)]
    
    # Display recommendations table
    st.subheader("Recommendations List")
    display_df = filtered[['product_name', 'recommendation_type', 'current_stock', 
                         'reorder_point', 'safety_stock', 'stockout_risk', 'priority', 'reason']].copy()
    display_df = display_df.rename(columns={
        'product_name': 'Product',
        'recommendation_type': 'Type',
        'current_stock': 'Current Stock',
        'reorder_point': 'Reorder Point',
        'safety_stock': 'Safety Stock',
        'stockout_risk': 'Stockout Risk',
        'priority': 'Priority'
    })
    
    st.dataframe(display_df, use_container_width=True, height=400)


def show_performance(data):
    """Performance tab - accuracy metrics."""
    st.markdown('<h2 class="sub-header">📊 Model Performance</h2>', unsafe_allow_html=True)
    
    if 'baseline_results' not in data:
        st.warning("Baseline results not loaded")
        return
    
    results = data['baseline_results']
    
    # Model comparison
    st.subheader("Model Comparison")
    model_metrics = results.groupby('model').agg({
        'MAE': 'mean',
        'RMSE': 'mean',
        'MAPE': 'mean',
        'R2': 'mean'
    }).round(2)
    
    # Display metrics
    col1, col2, col3, col4 = st.columns(4)
    best_model = model_metrics['MAPE'].idxmin()
    
    with col1:
        st.metric("Best Model", best_model)
    with col2:
        st.metric("Best MAPE", f"{model_metrics.loc[best_model, 'MAPE']:.2f}%")
    with col3:
        st.metric("Avg MAE", f"{model_metrics['MAE'].mean():.2f}")
    with col4:
        st.metric("Avg RMSE", f"{model_metrics['RMSE'].mean():.2f}")
    
    st.markdown("---")
    
    # MAPE comparison chart
    fig = px.bar(model_metrics.reset_index(), x='model', y='MAPE',
                title="MAPE Comparison by Model",
                labels={'model': 'Model', 'MAPE': 'MAPE (%)'})
    st.plotly_chart(fig, use_container_width=True)
    
    # Detailed metrics table
    st.subheader("Detailed Metrics")
    st.dataframe(model_metrics, use_container_width=True)


def show_simulator(data):
    """Simulator tab - what-if analysis."""
    st.markdown('<h2 class="sub-header">🔮 Scenario Simulator</h2>', unsafe_allow_html=True)
    
    # Scenario type selector
    scenario_type = st.selectbox(
        "Select Scenario Type",
        ["Demand Change", "Lead Time Change", "Service Level Change"]
    )
    
    if scenario_type == "Demand Change":
        st.subheader("What if demand changes?")
        change_pct = st.slider("Demand Change (%)", -50, 50, 20, step=5)
        
        if st.button("Run Simulation"):
            from src.optimization.simulator import ScenarioSimulator
            simulator = ScenarioSimulator()
            result = simulator.simulate_demand_change(change_pct / 100)
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Avg Stockout Risk", f"{result['stockout_risk'].mean():.4f}")
            with col2:
                st.metric("Avg Cost Change", f"{result['cost_change_pct'].mean():.2f}%")
            with col3:
                st.metric("High Risk Products", int((result['stockout_risk'] > 0.5).sum()))
            
            # Top affected products
            st.subheader("Top 10 Most Affected Products")
            top10 = result.nlargest(10, 'stockout_risk')[['product_name', 'stockout_risk', 'cost_change_pct']]
            st.dataframe(top10, use_container_width=True)
    
    elif scenario_type == "Lead Time Change":
        st.subheader("What if lead time changes?")
        new_lt = st.slider("New Lead Time (days)", 1, 14, 5, step=1)
        
        if st.button("Run Simulation"):
            from src.optimization.simulator import ScenarioSimulator
            simulator = ScenarioSimulator()
            result = simulator.simulate_lead_time_change(new_lt)
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Avg Stockout Risk", f"{result['stockout_risk'].mean():.4f}")
            with col2:
                st.metric("Total Additional Stock Needed", f"{result['additional_stock_needed'].sum():.0f} units")
    
    elif scenario_type == "Service Level Change":
        st.subheader("What if service level target changes?")
        new_sl = st.slider("New Service Level (%)", 85, 99, 95, step=1)
        
        if st.button("Run Simulation"):
            from src.optimization.simulator import ScenarioSimulator
            simulator = ScenarioSimulator()
            result = simulator.simulate_service_level_change(new_sl / 100)
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Avg Holding Cost Increase", f"{result['holding_cost_increase_pct'].mean():.2f}%")
            with col2:
                st.metric("Additional Inventory Value", f"${result['additional_inventory_value'].sum():.2f}")


def show_cost_analysis(data):
    """Cost Analysis tab - projected savings."""
    st.markdown('<h2 class="sub-header">💰 Cost Analysis</h2>', unsafe_allow_html=True)
    
    if 'optimization' not in data:
        st.warning("Optimization data not loaded")
        return
    
    opt = data['optimization']
    
    # Cost metrics
    st.subheader("Current Inventory Costs")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        total_ordering = opt['annual_ordering_cost'].sum()
        st.metric("Total Ordering Cost", f"${total_ordering:,.2f}")
    with col2:
        total_holding = opt['annual_holding_cost'].sum()
        st.metric("Total Holding Cost", f"${total_holding:,.2f}")
    with col3:
        total_cost = opt['total_annual_cost'].sum()
        st.metric("Total Annual Cost", f"${total_cost:,.2f}")
    with col4:
        avg_cost_per_product = total_cost / len(opt)
        st.metric("Avg Cost/Product", f"${avg_cost_per_product:.2f}")
    
    st.markdown("---")
    
    # Cost distribution
    st.subheader("Cost Distribution")
    cost_df = pd.DataFrame({
        'Cost Type': ['Ordering Cost', 'Holding Cost'],
        'Amount': [total_ordering, total_holding]
    })
    fig = px.pie(cost_df, values='Amount', names='Cost Type',
                title="Cost Distribution")
    st.plotly_chart(fig, use_container_width=True)
    
    # Top 10 cost products
    st.subheader("Top 10 Products by Annual Cost")
    top10_cost = opt.nlargest(10, 'total_annual_cost')[['product_name', 'annual_ordering_cost', 'annual_holding_cost', 'total_annual_cost']]
    st.dataframe(top10_cost, use_container_width=True)


if __name__ == "__main__":
    main()
