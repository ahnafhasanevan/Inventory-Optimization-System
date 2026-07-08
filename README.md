# AI-Powered Inventory Optimization System

This project builds an end-to-end inventory planning and demand forecasting workflow using the Instacart Market Basket Analysis dataset. It combines data preprocessing, forecasting, optimization, scenario simulation, and an interactive dashboard to support better inventory decisions.

## Project Goal

The main objective is to help an organization:
- forecast product demand,
- identify reorder and stockout risks,
- optimize inventory levels,
- simulate business scenarios,
- and visualize results through a dashboard.

## Key Features

- Data preprocessing and cleaning pipeline
- Demand forecasting with baseline and advanced models
- Inventory optimization with reorder recommendations
- What-if scenario simulation
- Streamlit dashboard for interactive analysis
- FastAPI endpoints for model and inventory access
- DVC-based data versioning for large datasets
- Automated setup through Python scripts

## Project Structure

- [src](src) - Main source code
  - [src/data_preprocessing](src/data_preprocessing) - Data loading and transformation
  - [src/feature_engineering](src/feature_engineering) - Feature generation
  - [src/models](src/models) - Forecasting models
  - [src/optimization](src/optimization) - Inventory optimization and simulation
  - [src/api](src/api) - FastAPI backend
  - [src/dashboard](src/dashboard) - Streamlit dashboard
- [dataset](dataset) - Raw Instacart CSV files
- [data](data) - Processed outputs and generated artifacts
- [notebooks](notebooks) - Analysis notebooks
- [sql](sql) - Database schema scripts
- [tests](tests) - Test suite
- [config](config) - Project configuration

## Tech Stack

- Python
- Pandas / NumPy
- Scikit-learn
- XGBoost
- Prophet
- Streamlit
- Plotly
- FastAPI
- DVC
- Pytest

## Setup Instructions

1. Create and activate a virtual environment
   ```bash
   python -m venv venv
   venv\Scripts\activate
   ```

2. Install dependencies
   ```bash
   pip install -r requirements.txt
   ```

3. Configure environment variables
   - Copy [.env.example](.env.example) to [.env](.env) and update database settings if needed.

4. Run the setup workflow
   ```bash
   python setup.py --quick
   ```

## Run the Project

### Dashboard
```bash
streamlit run src/dashboard/app.py
```

### API
```bash
uvicorn src.api.main:app --reload
```

### Tests
```bash
pytest tests/test_all.py -v
```

## Data Management

This repository uses DVC for large files such as raw and processed data.
- Raw dataset files are tracked through [dataset.dvc](dataset.dvc)
- Processed data is tracked through [data/processed.dvc](data/processed.dvc)

If you clone the repository and need the data files locally, use:
```bash
dvc pull
```

## Notes

- The project expects PostgreSQL for database-backed features.
- Some pipeline steps may take time depending on the size of the dataset.
- The repository uses [.gitignore](.gitignore) to avoid committing local environment files, generated artifacts, and large data folders.
