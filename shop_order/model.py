"""Train the quantile models and predict a demand range."""

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd

from shop_order.features import FEATURES

QUANTILES = [0.10, 0.25, 0.50, 0.75, 0.90]


@dataclass
class DemandModel:
    """One LightGBM model per quantile, plus a festival multiplier."""

    models: dict[float, lgb.LGBMRegressor]
    festival_uplift: float = 1.0

    def predict_range(self, rows: pd.DataFrame, use_uplift: bool = True) -> pd.DataFrame:
        """Return one column per quantile, never negative and sorted low to high."""
        pred = np.column_stack([self.models[q].predict(rows[FEATURES]) for q in QUANTILES])
        pred = pd.DataFrame(
            np.sort(np.maximum(pred, 0), axis=1), columns=QUANTILES, index=rows.index
        )
        if use_uplift:
            uplift = np.where(rows["is_festival"] == 1, self.festival_uplift, 1.0)
            pred = pred.mul(uplift, axis=0)
        return pred


def train_model(train: pd.DataFrame, valid: pd.DataFrame) -> DemandModel:
    """Fit all quantiles with early stopping, then learn the festival multiplier."""
    models = {}
    for q in QUANTILES:
        model = lgb.LGBMRegressor(
            objective="quantile", alpha=q, n_estimators=1000, learning_rate=0.03,
            num_leaves=8, min_child_samples=30, random_state=42, verbose=-1,
        )
        model.fit(
            train[FEATURES], train["demand"],
            eval_set=[(valid[FEATURES], valid["demand"])],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        models[q] = model

    # Festivals are too rare for the trees (fewer rows than min_child_samples),
    # so one multiplier is learned from the training data instead.
    result = DemandModel(models)
    festivals = train[train["is_festival"] == 1]
    if not festivals.empty:
        expected = result.predict_range(festivals, use_uplift=False)[0.50].sum()
        result.festival_uplift = float(festivals["demand"].sum() / expected)
    return result
