# StorePulse AI - Retail Sales Forecaster

This is a retail planning web app I created to estimate next month's sales revenue across different store zones and departments (Electronics, Groceries, Apparel, and Home & Kitchen). Along with the revenue forecast, it gives practical stock and discount suggestions for store managers.

## What I Used
- Python, Pandas, and NumPy for monthly sales grouping and lag feature creation
- SQLite (`retail_sales.db`) for storing 24 months of store sales records
- Scikit-Learn (Linear Regression and Random Forest Regressor)
- Flask, HTML, and CSS for the department-themed store planner UI

## How It Works
Running `setup_and_train.py` creates the SQLite sales table, calculates previous month sales as a lag feature, and trains a Random Forest Regressor to predict upcoming monthly revenue.

When a user selects a department, store zone, target month, and planned discount in `server.py`, the app predicts the expected revenue, calculates the percentage change from the previous month, and displays three action tips for inventory, pricing, and store display.

## Steps to Run Locally
1. Install libraries: `pip install -r requirements.txt`
2. Build database and train model: `python setup_and_train.py`
3. Run the server: `python server.py`
4. Open `http://127.0.0.1:5001` in a browser
