# Retail Demand Forecasting — end-to-end MLOps

Forecast daily sales per store–item (10 stores × 50 items, Kaggle "Store Item Demand Forecasting Challenge") and run the model like a production system.

> Work in progress. Full architecture, run instructions and results come in Phase 5.

## Setup

```bash
uv venv retail_venv --python 3.11   # create an empty virtual environment
source retail_venv/bin/activate
uv sync --active                    # install the exact pinned deps from uv.lock into it
python -m src.ingest     # step 1: data/raw/train.csv -> data/processed/{history,production}.parquet
```
