# AI-Powered Inventory Optimization System

This project is a practical machine learning and optimization workflow for inventory management using the Instacart Market Basket Analysis dataset. It combines data preprocessing, forecasting, inventory optimization, scenario simulation, and an interactive dashboard to support better replenishment decisions.

## What this project does

The system helps an organization:
- forecast product demand,
- detect stockout and overstock risks,
- generate reorder recommendations,
- simulate business scenarios such as demand shifts or lead time changes,
- and visualize insights through a dashboard and API.

## Main features

- End-to-end data preprocessing pipeline
- Baseline and advanced demand forecasting
- Inventory optimization logic with safety stock and reorder recommendations
- Scenario simulation for what-if analysis
- Streamlit dashboard for interactive reporting
- FastAPI backend for model and inventory endpoints
- DVC-based data versioning for large datasets
- Automated setup through Python scripts
- Test suite for core project functionality

## Project structure

- [src](src) - Application source code
  - [src/data_preprocessing](src/data_preprocessing) - Data loading and transformation
  - [src/feature_engineering](src/feature_engineering) - Feature generation for modeling
  - [src/models](src/models) - Forecasting and model training logic
  - [src/optimization](src/optimization) - Inventory optimization and simulation
  - [src/api](src/api) - FastAPI backend services
  - [src/dashboard](src/dashboard) - Streamlit dashboard app
- [dataset](dataset) - Raw Instacart CSV files
- [data](data) - Processed outputs and generated artifacts
- [notebooks](notebooks) - Exploratory analysis notebooks
- [sql](sql) - Database schema scripts
- [tests](tests) - Automated tests
- [config](config) - Project configuration

## Technology stack

- Python
- Pandas and NumPy
- Scikit-learn
- XGBoost
- Prophet
- Streamlit
- Plotly
- FastAPI
- DVC
- Pytest

## Prerequisites

- Python 3.9 or newer
- PostgreSQL (recommended for database-backed workflow)
- Git
- A virtual environment tool such as venv

## Quick start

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
   - Copy [.env.example](.env.example) to [.env](.env)
   - Update the database connection values if needed

4. Run the setup workflow
   ```bash
   python setup.py --quick
   ```

## Run the project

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

## Project workflow

The repository is designed to be used in stages:
1. Prepare and preprocess raw data
2. Build forecasting models and evaluate performance
3. Run inventory optimization and generate recommendations
4. Simulate scenarios and explore results through the dashboard

## Data management with DVC

This repository uses DVC for large files such as raw and processed datasets.
- Raw dataset files are tracked through [dataset.dvc](dataset.dvc)
- Processed data is tracked through [data/processed.dvc](data/processed.dvc)

If you clone the repository and need the data files locally, run:
```bash
dvc pull
```

If you add or update data artifacts, use:
```bash
dvc add <path-to-data>
```

## Git and repository notes

- The repository uses [.gitignore](.gitignore) to avoid committing local environment files, generated artifacts, caches, and large data folders.
- The raw dataset is intentionally kept out of regular Git tracking and is managed through DVC.
- The project documentation, source code, and configuration files are intended to be versioned normally.

## Contribution guide

If you plan to contribute:
- keep changes focused and well documented,
- update the README if the setup or workflow changes,
- run tests before submitting changes,
- and make sure new data files are handled through DVC instead of plain Git.

## Notes

- The project expects PostgreSQL for the database-backed workflow.
- Some pipeline steps may take time depending on the size of the dataset.
- This project is mainly intended for educational and demonstration purposes.
