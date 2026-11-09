import sqlite3
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error

DB_NAME = "retail_sales.db"

def create_sales_database():
    np.random.seed(42)
    regions = ["South", "North", "West", "East"]
    categories = ["Electronics", "Apparel", "Groceries", "Home & Kitchen"]
    base_map = {"Electronics": 420000, "Apparel": 260000, "Groceries": 340000, "Home & Kitchen": 210000}
    region_factor = {"South": 1.15, "West": 1.10, "North": 1.00, "East": 0.90}

    rows = []
    order_id = 5001
    for year in [2025, 2026]:
        for month in range(1, 13):
            seasonal = 1.28 if month in [10, 11, 12] else (1.10 if month in [1, 4, 5] else 0.95)
            for region in regions:
                for category in categories:
                    discount = int(np.random.choice([5, 10, 15, 20, 25]))
                    orders_count = int(np.random.randint(35, 95) * seasonal)
                    revenue = round(base_map[category] * region_factor[region] * seasonal * (1 + discount * 0.012) * np.random.normal(1.0, 0.06), 2)
                    rows.append({
                        "record_id": order_id, "year": year, "month_num": month,
                        "region": region, "category": category, "orders_count": orders_count,
                        "promo_discount_pct": discount, "monthly_revenue": revenue
                    })
                    order_id += 1

    df = pd.DataFrame(rows)
    conn = sqlite3.connect(DB_NAME)
    df.to_sql("monthly_sales", conn, if_exists="replace", index=False)
    conn.close()
    print("[1/3] SQLite database created with", len(df), "records.")

def load_and_prepare_data():
    conn = sqlite3.connect(DB_NAME)
    summary_df = pd.read_sql_query("""
        SELECT category, SUM(orders_count) AS total_orders,
               ROUND(AVG(monthly_revenue), 0) AS avg_monthly_sales,
               ROUND(AVG(promo_discount_pct), 1) AS avg_discount
        FROM monthly_sales GROUP BY category ORDER BY avg_monthly_sales DESC;
    """, conn)
    print("\n--- SQL Category Summary ---")
    print(summary_df.to_string(index=False))

    df = pd.read_sql_query("SELECT * FROM monthly_sales ORDER BY region, category, year, month_num;", conn)
    conn.close()
    df["prev_month_sales"] = df.groupby(["region", "category"])["monthly_revenue"].shift(1)
    df["prev_month_sales"] = df["prev_month_sales"].fillna(df["monthly_revenue"] * 0.94)
    print("[2/3] Lag sales features engineered.")
    return df

def train_forecast_model(df):
    X = pd.get_dummies(df[["region", "category", "month_num", "promo_discount_pct", "prev_month_sales"]], drop_first=False)
    y = df["monthly_revenue"]
    feature_cols = list(X.columns)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest Regressor": RandomForestRegressor(n_estimators=120, random_state=42)
    }

    best_model, best_r2, metrics = None, -999, []
    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        preds = model.predict(X_test_scaled)
        r2 = round(r2_score(y_test, preds) * 100, 1)
        mae = round(mean_absolute_error(y_test, preds), 0)
        metrics.append({"Model": name, "Confidence_Score": r2, "Avg_Error_INR": mae})
        if r2 >= best_r2:
            best_r2, best_model = r2, model

    metrics_df = pd.DataFrame(metrics)
    print("\n--- Model Evaluation ---")
    print(metrics_df.to_string(index=False))
    joblib.dump(best_model, "sales_model.pkl")
    joblib.dump(scaler, "sales_scaler.pkl")
    joblib.dump(feature_cols, "feature_cols.pkl")
    metrics_df.to_csv("forecast_metrics.csv", index=False)
    print("[3/3] Best model saved!")

if __name__ == "__main__":
    create_sales_database()
    train_forecast_model(load_and_prepare_data())
