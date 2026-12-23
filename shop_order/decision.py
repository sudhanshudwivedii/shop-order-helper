"""Turn a demand range into an order quantity (the newsvendor rule)."""

import numpy as np


def critical_ratio(cost_lost_sale: float, cost_leftover: float) -> float:
    """Return the demand quantile that gives the lowest expected cost."""
    if cost_lost_sale <= 0 or cost_leftover <= 0:
        raise ValueError("Both costs must be greater than zero")
    return cost_lost_sale / (cost_lost_sale + cost_leftover)


def order_quantity(quantiles, predictions, cost_lost_sale: float, cost_leftover: float) -> int:
    """Read the order from the predicted range. Extreme ratios use the nearest end."""
    ratio = critical_ratio(cost_lost_sale, cost_leftover)
    return round(float(np.interp(ratio, quantiles, predictions)))


def average_cost(demand, order, cost_lost_sale: float = 30, cost_leftover: float = 10) -> float:
    """Average rupees lost per product per day."""
    lost = np.maximum(demand - order, 0)
    leftover = np.maximum(order - demand, 0)
    return float((cost_lost_sale * lost + cost_leftover * leftover).mean())
