import joblib
import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import train as pipeline
from shop_order.data import clean_sales, load_sales
from shop_order.decision import average_cost, critical_ratio, order_quantity
from shop_order.features import FEATURES, add_features, next_day_features
from shop_order.model import QUANTILES


@pytest.fixture(scope="session")
def clean():
    return clean_sales(load_sales(pipeline.DATA_PATH))


@pytest.fixture(scope="session")
def data(clean):
    return add_features(clean)


@pytest.fixture(scope="session")
def bundle():
    return joblib.load(pipeline.MODEL_PATH)


def test_critical_ratio():
    assert critical_ratio(30, 10) == 0.75
    with pytest.raises(ValueError):
        critical_ratio(0, 10)


def test_running_out_costs_more_than_leftovers():
    assert average_cost(np.array([20]), np.array([15])) == 150
    assert average_cost(np.array([20]), np.array([25])) == 50


def test_order_stays_inside_the_predicted_range():
    pred = [10, 12, 14, 16, 22]
    assert order_quantity(QUANTILES, pred, 30, 10) == 16
    assert order_quantity(QUANTILES, pred, 1000, 1) == 22
    assert order_quantity(QUANTILES, pred, 1, 1000) == 10


@pytest.mark.parametrize("column, value, message", [
    ("units_sold", -1, "negative"),
    ("price_inr", None, "empty"),
])
def test_bad_files_are_rejected(tmp_path, column, value, message):
    df = pd.read_csv(pipeline.DATA_PATH).head(5).astype({column: object})
    df.loc[0, column] = value
    df.to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(ValueError, match=message):
        load_sales(tmp_path / "bad.csv")


def test_stockout_days_are_unknown_demand(clean):
    stockouts = clean[clean["stockout_flag"] == 1]
    assert len(stockouts) > 0
    assert stockouts["demand"].isna().all()
    assert (stockouts["demand_filled"] > 0).all()


def test_features_do_not_use_the_same_or_future_days(clean):
    """Changing sales from a day onwards must not change that day's features."""
    day = pd.Timestamp("2025-09-01")
    changed = clean.drop(columns=["baseline", "demand", "demand_filled", "weekday"])
    changed.loc[changed["date"] >= day, "units_sold"] = 999
    changed.loc[changed["date"] >= day, "stockout_flag"] = 0
    before = add_features(clean).query("date == @day")[[*FEATURES, "baseline"]]
    after = add_features(clean_sales(changed)).query("date == @day")[[*FEATURES, "baseline"]]
    pd.testing.assert_frame_equal(before, after)


def test_app_features_match_training_features(clean, data):
    products = list(data["product"].cat.categories)
    rows = data[data["date"] >= "2025-09-15"].sample(30, random_state=1)
    for _, row in rows.iterrows():
        day, built = next_day_features(
            clean[clean["date"] < row["date"]], row["product"], row["price_inr"],
            row["promo"], row["is_festival"], products,
        )
        assert day == row["date"]
        for name in FEATURES[1:]:
            assert built.iloc[0][name] == pytest.approx(row[name]), name


def test_model_beats_both_baselines_on_test_data(data, bundle):
    train, _, test = pipeline.split_by_time(data)
    assert train["date"].max() < test["date"].min()
    cost = pipeline.evaluate(bundle["model"], train, test)
    assert cost["model"] < cost["baseline + buffer"] < cost["baseline"]


def test_app_shows_a_larger_order_on_festivals():
    app = AppTest.from_file(str(pipeline.ROOT / "app.py"), default_timeout=60).run()
    app.selectbox[0].set_value("Rice 5kg").run()
    normal = int(app.metric[0].value.split()[0])
    next(t for t in app.toggle if "Festival" in t.label).set_value(True).run()
    assert not app.exception
    assert int(app.metric[0].value.split()[0]) > normal
