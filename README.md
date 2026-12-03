# wafer_excursion_triage

Triage wafer excursions from wafer bin maps: classify the defect pattern on each
wafer (Center, Edge-Ring, Scratch, ...) and point toward likely process causes.

Data: [WM-811K](https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map),
811,457 wafer maps from 46,393 lots, about 172k of them labeled with one of
eight defect patterns or `none`.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Data

Create a Kaggle API token (Kaggle → Settings → API → Generate New Token), then:

```bash
export KAGGLE_API_TOKEN=...
python scripts/download_data.py --summary
```

The dataset is cached by `kagglehub` and linked into `data/raw/`. Nothing under
`data/` is committed.

In GitHub Actions, the same token is read from the `KAGGLE_API_TOKEN` repository
secret. Run the **data-check** workflow manually (Actions → data-check → Run
workflow) to confirm the download works.

## Layout

```
src/wafer_triage/   package code (data loading, later features and models)
scripts/            command-line entry points
notebooks/          exploration
tests/              unit tests (run with `pytest`)
```
