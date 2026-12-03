# persona-study

Customer personas from Amazon Reviews 2023: Quail AI functions vs classic clustering.

## Layout

```
data/raw/          downloads (.jsonl.gz), never edited          (not in git)
data/interim/      scratch SQLite from build_tables.py          (not in git)
data/processed/    customers/reviews tables + samples per dataset (not in git)
src/               scripts: build_tables.py, kmeans_baseline.py
notebooks/         01_explore_data.ipynb, ...
results/           outputs per dataset and method
```

## Run

From this folder:

```
py -m venv .venv
.venv\Scripts\activate
py -m pip install -r requirements.txt

py src/build_tables.py --category Beauty_and_Personal_Care --min-reviews 5 --format csv
py src/kmeans_baseline.py data/processed/beauty_and_personal_care/sample_customers.csv
```
