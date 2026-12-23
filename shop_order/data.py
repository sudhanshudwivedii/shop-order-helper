"""Load the sales file and handle stock-out days."""

from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = {
    "date", "store_id", "product", "units_sold", "price_inr",
    "promo", "is_festival", "stockout_flag",
}


def load_sales(path: str | Path) -> pd.DataFrame:
    """Read the sales CSV and stop early if the data is not usable."""
    df = pd.read_csv(path, parse_dates=["date"])
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if df[list(REQUIRED_COLUMNS)].isna().any().any():
        raise ValueError("The file has empty values")
    if df.duplicated(subset=["date", "store_id", "product"]).any():
        raise ValueError("The file has duplicate rows for the same day and product")
    if (df["units_sold"] < 0).any():
        raise ValueError("units_sold cannot be negative")
    if df["store_id"].nunique() > 1:
        raise ValueError("Only one store per file is supported")
    return df


def clean_sales(df: pd.DataFrame) -> pd.DataFrame:
    """Treat stock-out days as unknown demand, not as zero demand.

    `demand` is empty on stock-out days, so those rows are never used as targets.
    `demand_filled` uses the last four same weekdays and is only used in features.
    """
    clean = df.sort_values(["product", "date"]).reset_index(drop=True)
    clean["weekday"] = clean["date"].dt.dayofweek
    clean["demand"] = clean["units_sold"].astype(float)
    clean.loc[clean["stockout_flag"] == 1, "demand"] = np.nan

    # shift(1) keeps the current day out of its own average (no data leakage).
    clean["baseline"] = clean.groupby(["product", "weekday"])["demand"].transform(
        lambda s: s.shift(1).rolling(4, min_periods=1).mean()
    )
    clean["demand_filled"] = clean["demand"].fillna(clean["baseline"])
    return clean
