"""Create model features, for training and for one future day."""

import pandas as pd

FEATURES = [
    "product", "weekday", "month", "is_weekend", "is_festival", "promo",
    "price_ratio", "lag_1", "lag_7", "lag_14", "avg_7", "avg_28",
]


def add_features(clean: pd.DataFrame) -> pd.DataFrame:
    """Add calendar, past-demand and price features to every row."""
    data = clean.copy()
    data["month"] = data["date"].dt.month
    data["is_weekend"] = (data["weekday"] >= 5).astype(int)

    demand = data.groupby("product")["demand_filled"]
    for days in (1, 7, 14):
        data[f"lag_{days}"] = demand.shift(days)
    for days in (7, 28):
        data[f"avg_{days}"] = demand.transform(lambda s, d=days: s.shift(1).rolling(d).mean())

    usual_price = data.groupby("product")["price_inr"].transform(
        lambda s: s.shift(1).rolling(28).median()
    )
    data["price_ratio"] = data["price_inr"] / usual_price
    data["product"] = data["product"].astype("category")
    return data


def next_day_features(
    history: pd.DataFrame, product: str, price: float,
    promo: bool, is_festival: bool, products: list[str],
) -> tuple[pd.Timestamp, pd.DataFrame]:
    """Build the same features as `add_features` for the day after the history ends."""
    past = history[history["product"] == product].sort_values("date")
    if len(past) < 28:
        raise ValueError(f"Need at least 28 days of history for {product!r}")
    demand = past["demand_filled"]
    day = past["date"].max() + pd.Timedelta(days=1)
    row = pd.DataFrame([{
        "product": product,
        "weekday": day.dayofweek,
        "month": day.month,
        "is_weekend": int(day.dayofweek >= 5),
        "is_festival": int(is_festival),
        "promo": int(promo),
        "price_ratio": price / past["price_inr"].tail(28).median(),
        "lag_1": demand.iloc[-1],
        "lag_7": demand.iloc[-7],
        "lag_14": demand.iloc[-14],
        "avg_7": demand.tail(7).mean(),
        "avg_28": demand.tail(28).mean(),
    }])
    row["product"] = pd.Categorical(row["product"], categories=products)
    return day, row[FEATURES]
