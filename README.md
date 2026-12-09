# wafer_excursion_triage

**Live demo:** https://data2dev.github.io/wafer_excursion_triage/

Triage wafer excursions from wafer bin maps: classify the defect pattern on each
wafer (Center, Edge-Ring, Scratch, ...) and point toward likely process causes.

Data: [WM-811K](https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map),
811,457 wafer maps from 46,293 lots; 172,950 are labeled with one of eight defect
patterns or `none`. See `notebooks/01_eda.ipynb` for the exploratory analysis.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Data

The dataset is public and downloads without credentials. A Kaggle API token
(`KAGGLE_API_TOKEN`) is optional.

```bash
python scripts/download_data.py --summary
```

`LSWMD.pkl` is a Python 2 pickle; `wafer_triage.data.load` handles the legacy format.
`data.load_cached()` writes a cleaned copy to `data/processed/` so later loads take seconds.

The dataset is cached by `kagglehub` and linked into `data/raw/`. Nothing under
`data/` is committed.

In GitHub Actions, the same token is read from the `KAGGLE_API_TOKEN` repository
secret. Run the **data-check** workflow manually (Actions → data-check → Run
workflow) to confirm the download works.

## Baseline model

```bash
python scripts/train_baseline.py      # ~7 min on 2 CPUs; features cached after first run
```

37 spatial features plus gradient boosting, evaluated on a **lot-grouped** split (no lot
in more than one of train/val/test): **macro-F1 0.860** on 9 classes, and 0.93
recall/precision for detecting any defect pattern. See [`reports/baseline.md`](reports/baseline.md).

## Excursion scenario: SPC → OCAP → commonality → containment

```bash
python scripts/predict_oof.py     # out-of-fold ADC predictions (~6 min)
python scripts/run_excursion.py   # simulated line + the full response (~1 min)
```

Real WM-811K wafers and real model classifications on a simulated 60-day line (DEP →
ETCH → CMP). A faulty PM on one etch tool causes an Edge-Loc excursion. The Edge-Loc
p-chart signals the next day, commonality points to the tool (adjusted p 1.6e-7, nothing
else significant), 10 lots are contained and triaged, and the chart returns to baseline
after the tool is inhibited. Walkthrough and figures in
[`reports/excursion/README.md`](reports/excursion/README.md).

## Review routing and label audit

```bash
python scripts/review_and_audit.py   # ~1 min, after predict_oof.py
```

Wafers with ADC confidence below 0.95 go to manual review: 5.4% of wafers, catching 66%
of ADC errors (macro-F1 0.85 → 0.94 after review). The audit found 3,158 exact duplicate
maps linking the dataset's original Training and Test sets, 14 identical maps with
conflicting labels, and 1,163 confident disagreements to review. See
[`reports/review/README.md`](reports/review/README.md).

## Demo page

`demo/index.html` is one self-contained page (about 235 KB, works offline) that walks
through the data, the model and the Edge-Loc pattern, then the excursion in OCAP order:
detect and confirm with the real wafer maps, line
health across all 8 patterns, tool commonality, containment lot by lot, review routing
and label audit, and close-out. Open it in any browser.

```bash
python scripts/build_demo.py   # rebuild from demo/template.html after re-running the reports
```

## Development

```bash
pip install -e ".[dev]"
pre-commit install          # ruff lint/format + safety hooks on every commit
ruff check . && ruff format --check .
pytest --cov
```

## CI/CD

| Workflow | Trigger | What it does |
|---|---|---|
| `CI` | every PR, push to `main` | ruff lint + format check → pytest on Python 3.10–3.13 with coverage → build and smoke-test the wheel |
| `data-check` | manual | downloads WM-811K with the `KAGGLE_API_TOKEN` secret and prints a summary |
| `Release` | push a `vX.Y.Z` tag | runs tests, checks the tag matches `__version__`, builds, publishes a GitHub release with the wheel |

Dependabot opens weekly PRs for pip and GitHub Actions updates.

To release: bump `__version__` in `src/wafer_triage/__init__.py` via a PR, merge, then
`git tag v0.2.0 && git push origin v0.2.0`.

## Layout

```
src/wafer_triage/   package code: data, features, splits, SPC, line simulation, commonality, plotting
scripts/            command-line entry points (download, train, predict, excursion)
reports/            committed results: metrics, figures, write-ups
notebooks/          exploration
tests/              unit tests (run with `pytest`)
```
