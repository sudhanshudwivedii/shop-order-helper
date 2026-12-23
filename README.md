# 🛒 Shop Order Helper

**[▶ Open the live app](https://shop-order-apper-yywtfnned9pjghr8bqbr89.streamlit.app/)** (free to use, no sign-in. If it is asleep, wake it up and wait a moment.)

A small shop must decide every day how much stock to buy. Too little means lost customers. Too much means leftover goods and blocked money.

This project predicts tomorrow's demand as a **range**, then recommends the **order quantity that is expected to cost the least**, using the owner's own costs.

[![Shop Order Helper app](docs/app.png)](https://shop-order-apper-yywtfnned9pjghr8bqbr89.streamlit.app/)

## Results

Average cost per product per day on the test period (15 Sep to 31 Dec 2025), when a lost sale costs ₹30 and a leftover unit costs ₹10:

| Ordering method | Validation | Test |
| --- | --- | --- |
| Average of the last 4 same weekdays | ₹82.56 | ₹67.73 |
| Same average + safety buffer | ₹70.19 | ₹61.93 |
| **Quantile model** | **₹62.14** | **₹57.01** |
| Quantile model + festival fix | ₹59.65 | ₹53.08 |

- The fair comparison is with the buffer method, because both order some extra stock. The model costs **about 8% less** on the test period.
- The festival fix was added after looking at the test results, so its test number is optimistic. It needs new data to confirm it.
- The 10% to 90% range contained 76% of test days. The target is 80%, so the range is slightly too narrow.

> **The sales data is generated, not from a real shop.** These numbers show that the method works on this data. They are not proof of savings in a real shop.

## How it works

```mermaid
flowchart LR
    A[Daily sales CSV] --> B[Clean data<br/>stock-out = unknown demand]
    B --> C[Features<br/>weekday, lags, price, festival]
    C --> D[5 LightGBM<br/>quantile models]
    D --> E[Demand range]
    E --> F[Newsvendor rule]
    G[Owner's costs] --> F
    F --> H[Order quantity]
```

**The newsvendor rule:** order at the quantile `lost sale cost / (lost sale cost + leftover cost)`. With ₹30 and ₹10 this is 0.75, so we order a little above the most likely demand.

## Main decisions

- **Sales are not demand.** On 39 days the shelf was empty. Those zeros are treated as unknown demand, not as zero demand.
- **No data leakage.** Every sales feature uses only past days, and a test checks this. The data is split by time, never shuffled.
- **A cost metric, not only MAE.** MAE treats ordering 5 too few and 5 too many as equal. For the shop, the first one costs three times more here.
- **Rare festivals.** There are only 27 festival rows in training, too few for the trees to learn from. One multiplier (1.85) is learned from the training data instead.

## Run it

Needs Python 3.13.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Train again and print the results table:

```bash
python train.py
```

Run the tests:

```bash
pip install -r requirements-dev.txt
pytest
```

## Project structure

```
app.py                   Streamlit app
train.py                 Train, evaluate and save the model
shop_order/data.py       Load, check and clean the sales file
shop_order/features.py   Features for training and for the app
shop_order/model.py      Quantile models and festival multiplier
shop_order/decision.py   Newsvendor rule and cost metric
data/                    Generated sales data (3 products, 2024 to 2025)
models/                  Trained model used by the app
tests/                   Automatic tests
```

## Limitations and next steps

- Test the method on real sales data.
- The app predicts only one day ahead, for the three products in the demo data.
- It ignores expiry dates, delivery time and stock already on the shelf.
- Costs are the same for every unit, with no bulk discounts.
- Next: let the owner upload sales, and track whether the error grows over time.
