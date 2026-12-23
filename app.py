"""Streamlit app: how many units should the shop order for tomorrow?"""

from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

from shop_order.decision import critical_ratio, order_quantity
from shop_order.features import next_day_features
from shop_order.model import QUANTILES

MODEL_PATH = Path(__file__).parent / "models" / "shop_model.joblib"

BLUE, ORANGE = "#257de0", "#f47230"
st.set_page_config(page_title="Shop Order Helper", page_icon="🛒", layout="centered")


@st.cache_resource
def load_bundle():
    return joblib.load(MODEL_PATH)


if not MODEL_PATH.exists():
    st.error("The model file is missing. Run `python train.py` first.")
    st.stop()

bundle = load_bundle()
history = bundle["history"]


st.title("🛒 Shop Order Helper")
st.write("Find out how many units to order for tomorrow.")

col1, col2 = st.columns(2)
product = col1.selectbox("Product", bundle["products"])
usual_price = int(history[history["product"] == product]["price_inr"].tail(28).median())
price = col2.number_input("Selling price (₹)", min_value=1, value=usual_price, key=f"price_{product}")
promo = col1.toggle("Discount tomorrow?")
is_festival = col2.toggle("Festival tomorrow?")
cost_lost = col1.number_input("Loss if one customer finds no stock (₹)", min_value=1, value=30)
cost_left = col2.number_input("Loss if one unit is left over (₹)", min_value=1, value=10)

day, features = next_day_features(
    history, product, price, promo, is_festival, bundle["products"]
)
pred = bundle["model"].predict_range(features).iloc[0]
order = order_quantity(QUANTILES, pred, cost_lost, cost_left)
low, likely, high = round(pred[0.10]), round(pred[0.50]), round(pred[0.90])

st.divider()
m1, m2, m3 = st.columns(3)
m1.metric("Order this many", f"{order} units")
m2.metric("Most likely demand", f"{likely} units")
m3.metric("Slow day to busy day", f"{low} to {high}")

if cost_lost > cost_left:
    st.info("Losing a customer costs you more than a leftover unit, so we order a little extra.")
elif cost_lost < cost_left:
    st.info("A leftover unit costs you more than losing a customer, so we order carefully.")
else:
    st.info("Both losses are equal, so we order the most likely demand.")

if not 0.8 <= price / usual_price <= 1.2:
    st.warning("This price is far from your usual price, so the prediction is less reliable.")
if not QUANTILES[0] <= critical_ratio(cost_lost, cost_left) <= QUANTILES[-1]:
    st.warning("One cost is much bigger than the other. The order is limited to our predicted range.")

st.subheader(f"Last 4 weeks and the forecast for {day:%d %b %Y}")
recent = history[history["product"] == product].sort_values("date").tail(28)
recent = recent[["date", "demand_filled"]].rename(columns={"demand_filled": "units"})
forecast = pd.DataFrame({"date": [day], "low": [low], "units": [likely], "high": [high]})

line = alt.Chart(recent).mark_line(color=BLUE, strokeWidth=2, point=alt.OverlayMarkDef(color=BLUE, size=40)).encode(
    x=alt.X("date:T", title=None, axis=alt.Axis(format="%d %b", grid=False)),
    y=alt.Y("units:Q", title="Units per day", scale=alt.Scale(zero=True)),
    tooltip=[alt.Tooltip("date:T", title="Date"), alt.Tooltip("units:Q", title="Units", format=".0f")],
)
tips = [alt.Tooltip("low:Q", title="Slow day"), alt.Tooltip("units:Q", title="Most likely"),
        alt.Tooltip("high:Q", title="Busy day")]
bar = alt.Chart(forecast).mark_rule(color=ORANGE, strokeWidth=4).encode(x="date:T", y="low:Q", y2="high:Q", tooltip=tips)
dot = alt.Chart(forecast).mark_circle(color=ORANGE, size=130, opacity=1).encode(x="date:T", y="units:Q", tooltip=tips)
st.altair_chart(line + bar + dot, width="stretch")
st.caption("Blue: past demand. Orange: forecast range, and the dot is the most likely value. "
           "Demo data: this sales history is generated, not from a real shop.")

with st.expander("See the numbers"):
    st.dataframe(recent.assign(date=recent["date"].dt.date).round(0), hide_index=True, width="stretch")
