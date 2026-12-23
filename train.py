"""Train the model, print the evaluation and save the file used by the app."""

from pathlib import Path

import joblib
import pandas as pd

from shop_order.data import clean_sales, load_sales
from shop_order.decision import average_cost
from shop_order.features import FEATURES, add_features
from shop_order.model import DemandModel, train_model

ROOT = Path(__file__).parent
DATA_PATH = ROOT / "data" / "shop_daily_sales.csv"
MODEL_PATH = ROOT / "models" / "shop_model.joblib"
VALID_START, TEST_START = "2025-06-01", "2025-09-15"


def split_by_time(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Oldest days for training, newest for testing. Rows without a target are dropped."""
    rows = data.dropna(subset=[*FEATURES, "demand"]).reset_index(drop=True)
    return (
        rows[rows["date"] < VALID_START],
        rows[(rows["date"] >= VALID_START) & (rows["date"] < TEST_START)],
        rows[rows["date"] >= TEST_START],
    )


def evaluate(model: DemandModel, train: pd.DataFrame, rows: pd.DataFrame) -> dict[str, float]:
    """Cost of each ordering method, with a lost sale at Rs 30 and a leftover at Rs 10."""
    error = train["demand"] - train["baseline"]
    buffer = error.groupby(train["product"], observed=True).quantile(0.75)
    safe_order = rows["baseline"] + rows["product"].map(buffer).astype(float)
    plain = model.predict_range(rows, use_uplift=False)[0.75]
    final = model.predict_range(rows)[0.75]
    return {
        "baseline": average_cost(rows["demand"], rows["baseline"].round()),
        "baseline + buffer": average_cost(rows["demand"], safe_order.round()),
        "model": average_cost(rows["demand"], plain.round()),
        "model + festival fix": average_cost(rows["demand"], final.round()),
    }


def main() -> None:
    clean = clean_sales(load_sales(DATA_PATH))
    data = add_features(clean)
    train, valid, test = split_by_time(data)
    model = train_model(train, valid)

    results = {
        "validation": evaluate(model, train, valid),
        "test": evaluate(model, train, test),
    }
    print("Average cost in rupees per product per day")
    print(pd.DataFrame(results).round(2))

    pred = model.predict_range(test, use_uplift=False)
    inside = test["demand"].between(pred[0.10], pred[0.90]).mean()
    print(f"Test days inside the 10-90% range: {inside:.1%}")

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({
        "model": model,
        "products": list(data["product"].cat.categories),
        "history": clean[["date", "product", "price_inr", "demand_filled"]],
    }, MODEL_PATH)
    print(f"Saved {MODEL_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
