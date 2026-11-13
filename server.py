import sqlite3
import joblib
import pandas as pd
from flask import Flask, render_template, request

app = Flask(__name__)
model = joblib.load("sales_model.pkl")
scaler = joblib.load("sales_scaler.pkl")
feature_cols = joblib.load("feature_cols.pkl")

MONTH_NAMES = {
    1: "January", 2: "February", 3: "March", 4: "April",
    5: "May", 6: "June", 7: "July", 8: "August",
    9: "September", 10: "October", 11: "November", 12: "December"
}

DEPT_THEMES = {
    "Electronics": {
        "css_class": "theme-electronics",
        "division": "Consumer Electronics & Gadgets Division",
        "tag": "TECH & APPLIANCES DEPT"
    },
    "Groceries": {
        "css_class": "theme-groceries",
        "division": "FMCG, Fresh Produce & Daily Essentials Division",
        "tag": "SUPERMARKET & GROCERY DEPT"
    },
    "Apparel": {
        "css_class": "theme-apparel",
        "division": "Fashion, Clothing & Seasonal Wear Division",
        "tag": "FASHION & APPAREL DEPT"
    },
    "Home & Kitchen": {
        "css_class": "theme-home",
        "division": "Home Decor, Cookware & Utility Division",
        "tag": "HOME & LIVING DEPT"
    }
}

PRESETS = {
    "festive": {"region": "South", "category": "Electronics", "month_num": 11, "promo_discount_pct": 18, "prev_month_sales": 460000},
    "regular": {"region": "North", "category": "Groceries", "month_num": 6, "promo_discount_pct": 10, "prev_month_sales": 320000},
    "clearance": {"region": "East", "category": "Apparel", "month_num": 2, "promo_discount_pct": 25, "prev_month_sales": 280000},
    "home": {"region": "West", "category": "Home & Kitchen", "month_num": 10, "promo_discount_pct": 15, "prev_month_sales": 240000},
}

def get_store_overview():
    conn = sqlite3.connect("retail_sales.db")
    total_orders = int(pd.read_sql_query("SELECT SUM(orders_count) AS total FROM monthly_sales;", conn)["total"][0])
    cat_df = pd.read_sql_query("""
        SELECT category, SUM(orders_count) AS orders,
               ROUND(AVG(monthly_revenue), 0) AS avg_sales,
               ROUND(AVG(promo_discount_pct), 1) AS avg_discount
        FROM monthly_sales GROUP BY category ORDER BY avg_sales DESC;
    """, conn)
    conn.close()

    confidence = float(pd.read_csv("forecast_metrics.csv")["Confidence_Score"].max())
    max_sales = float(cat_df["avg_sales"].max())

    categories = []
    for _, r in cat_df.iterrows():
        cat_name = str(r["category"])
        avg_val = float(r["avg_sales"])
        bar_pct = round((avg_val / max_sales) * 100)
        categories.append({
            "category": cat_name,
            "division": DEPT_THEMES[cat_name]["division"],
            "css_class": DEPT_THEMES[cat_name]["css_class"],
            "orders": "{:,}".format(int(r["orders"])),
            "avg_sales": "{:,}".format(int(avg_val)),
            "avg_discount": float(r["avg_discount"]),
            "bar_pct": bar_pct
        })

    return {
        "total_orders": "{:,}".format(total_orders),
        "top_category": str(cat_df.iloc[0]["category"]),
        "confidence": confidence,
        "categories": categories
    }

def generate_ai_advice(region, category, month_name, discount, growth_pct):
    advice = []
    if growth_pct >= 8:
        advice.append("Increase Warehouse Stock: Demand in the " + category + " department (" + region + " Zone) is projected to jump " + str(growth_pct) + "% in " + month_name + ". Order 15-20% extra units early.")
    elif growth_pct >= 0:
        advice.append("Maintain Regular Restocking: " + category + " sales in " + region + " show steady growth (+" + str(growth_pct) + "%). Continue weekly supplier replenishment.")
    else:
        advice.append("Avoid Over-Ordering: Projected demand drops by " + str(abs(growth_pct)) + "% compared to last month. Hold bulk orders and clear current shelf inventory first.")

    if discount >= 20:
        advice.append("Protect Department Profit: A " + str(int(discount)) + "% discount brings high customer traffic; pair fast-moving " + category + " items with high-margin add-ons.")
    elif discount <= 5:
        advice.append("Boost Weekend Footfall: Your " + str(int(discount)) + "% offer is low. Introduce a 10% weekend combo discount for the " + category + " section.")
    else:
        advice.append("Optimal Pricing Balance: A " + str(int(discount)) + "% promotional discount drives strong conversion while protecting " + category + " department margins.")

    if month_name in ["October", "November", "December"]:
        advice.append("Peak Season Display: " + month_name + " is high-traffic festive season. Set up front-aisle " + category + " displays and send SMS alerts 10 days early.")
    else:
        advice.append("Zone-Level Promotion: Highlight bestselling " + category + " products at store entrances and notify loyalty members in the " + region + " zone.")
    return advice

def run_forecast(form_data):
    region, category = str(form_data["region"]), str(form_data["category"])
    month_num = int(form_data["month_num"])
    month_name = MONTH_NAMES.get(month_num, "November")
    discount, prev_sales = float(form_data["promo_discount_pct"]), float(form_data["prev_month_sales"])

    input_df = pd.DataFrame([{"region": region, "category": category, "month_num": month_num, "promo_discount_pct": discount, "prev_month_sales": prev_sales}])
    encoded = pd.get_dummies(input_df, drop_first=False).reindex(columns=feature_cols, fill_value=0)
    predicted_sales = round(float(model.predict(scaler.transform(encoded))[0]), 0)
    growth_pct = round(((predicted_sales - prev_sales) / prev_sales) * 100, 1)

    return {
        "predicted_sales": "{:,}".format(int(predicted_sales)),
        "growth_pct": growth_pct,
        "month_name": month_name,
        "advice": generate_ai_advice(region, category, month_name, discount, growth_pct)
    }

@app.route("/", methods=["GET", "POST"])
def home():
    overview = get_store_overview()
    form_data = {"region": "South", "category": "Electronics", "month_num": 11, "promo_discount_pct": 15, "prev_month_sales": 480000}
    result = None

    preset = request.args.get("preset")
    if preset in PRESETS:
        form_data = PRESETS[preset]
        result = run_forecast(form_data)
    elif request.method == "POST":
        form_data = {
            "region": str(request.form["region"]),
            "category": str(request.form["category"]),
            "month_num": int(request.form["month_num"]),
            "promo_discount_pct": int(request.form["promo_discount_pct"]),
            "prev_month_sales": int(request.form["prev_month_sales"])
        }
        result = run_forecast(form_data)

    active_theme = DEPT_THEMES.get(form_data["category"], DEPT_THEMES["Electronics"])
    return render_template("index.html", overview=overview, form_data=form_data, result=result, theme=active_theme)

if __name__ == "__main__":
    app.run(port=5001, debug=True)
