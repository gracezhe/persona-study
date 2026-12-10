# persona-study

Customer personas from Amazon Reviews 2023 (Beauty and Personal Care): Quail AI functions
vs classic clustering vs an AI agent.

## How the scripts fit together

The scripts run in order. Each step **reads files the previous step wrote**; no script calls
another one directly. So to follow the study, follow the files:

```
 STEP 1  Prepare the data                         (once)
 ───────────────────────────────────────────────────────────────────────────────────
 src/build_tables.py   raw Amazon .jsonl.gz  ──►  sample_customers.csv  (10,000 customers,
 (= notebooks/00)                                  one row each: user_id + review history)
         │
         ▼
 src/make_split.py     sample_customers.csv  ──►  split.csv  (each customer: dev or test)
         │
         │   Every method below reads these two files, so they all use the same customers.
         ▼
 STEP 2  The methods                              (each writes assignments.csv + run.json)
 ───────────────────────────────────────────────────────────────────────────────────
 Method 1  src/kmeans_baseline.py              laptop     ──►  method1_.../  clusters
               │  also writes naming_input.json (20 example customers per cluster)
               ▼
 Method 2  src/quail_personas.py --mode name   Quail GPU  ──►  method2_.../  named clusters

 Method 3  src/quail_personas.py --mode classify --method 3      ──►  method3_.../
               (uses src/personas.json: LEK's 8 personas + "Not enough evidence")

 Method 4  src/quail_personas.py --mode discover   ──►  discover_dev/   (a phrase per dev customer)
               ▼
           src/quail_personas.py --mode tree       ──►  tree_dev_b16_seed2026/personas.json
               ▼
           src/quail_personas.py --mode classify --method 4      ──►  classify_all/

 Method 5  an AI agent in VS Code (not a script here; run folders C:\Users\ZHENG\m5_run1..3)

 STEP 3  Evaluation                               (not written yet)
 ───────────────────────────────────────────────────────────────────────────────────
 reads every method's assignments.csv and compares them
```

`data/processed/...` and `results/...` paths are shortened above; full paths are below.

## The files in `src/`

| File | Step | What it does | Reads | Writes |
|---|---|---|---|---|
| `build_tables.py` | 1 | Cleans the raw reviews and draws the 10,000-customer sample (seed 0). Same steps as `notebooks/00_clean_data.ipynb`. | `data/raw/*.jsonl.gz` | `data/processed/beauty_and_personal_care/` (`sample_customers.csv`, `sample_reviews.csv`, ...) |
| `make_split.py` | 1 | Splits the 10,000 into 7,000 dev / 3,000 test (seed 2026). | `sample_customers.csv` | `split.csv` |
| `kmeans_baseline.py` | Method 1 (+ Method 2's input) | TF-IDF or MiniLM vectors, k-means with k = 8, fit on dev. | `sample_customers.csv`, `split.csv` | `results/.../method1_kmeans_bottom-up/<tfidf or minilm>/` |
| `elbow.py` | Method 1, extra | Elbow plot for k = 2..15 (evidence for k only; k stays 8). | same as above | `.../method1_kmeans_bottom-up/elbow/` |
| `quail_personas.py` | Methods 2, 3, 4 + benchmark | Every Quail run, on a Modal GPU. One file because all Quail runs share the GPU setup; sections inside are numbered by method. | `sample_customers.csv`, `split.csv`, and the previous step's results | `results/.../method2_...`, `method3_...`, `method4_...` |
| `personas.json` | Method 3 | LEK's 8 personas + "Not enough evidence". | | |
| `run_record.py` | all | Helper, not run on its own: writes the standard `assignments.csv` and `run.json`. | | |
| `run_notebooks.py` | 1 | Runs notebooks 00 and 01 and saves their outputs. | | |

Why `quail_personas.py` holds several methods: Quail needs a GPU, so every Quail run goes
through one Modal app with one container image, and the methods share most of their code
(loading customers, checking every customer came back, writing the output files). Open its
top docstring for a map; `# =====` headings separate the methods.

## Run, in order

From this folder, with the environment active:

```
py -m venv .venv
.venv\Scripts\activate
py -m pip install -r requirements.txt
```

**Step 1, data (once):**

```
py src/build_tables.py --category Beauty_and_Personal_Care --format csv
py src/make_split.py --category Beauty_and_Personal_Care --seed 2026
```

**Step 2, methods** (Quail runs cost GPU time on Modal: check the cost first):

```
# Method 1 (laptop, free)
py src/kmeans_baseline.py data/processed/beauty_and_personal_care/sample_customers.csv
py src/kmeans_baseline.py data/processed/beauty_and_personal_care/sample_customers.csv --embed st

# Method 2 (needs Method 1 first)
modal run src/quail_personas.py --mode name --embed tfidf
modal run src/quail_personas.py --mode name --embed minilm

# Method 3
modal run src/quail_personas.py --mode classify --method 3 --role all

# Method 4 (three steps, in this order)
modal run src/quail_personas.py --mode discover --role dev
modal run src/quail_personas.py --mode tree
modal run src/quail_personas.py --mode classify --method 4 --role all --personas-json results/beauty_and_personal_care/method4_quail_bottom-up/tree_dev_b16_seed2026/personas.json
```

## Folders

```
data/raw/          downloads (.jsonl.gz), never edited                 (not in git)
data/interim/      scratch SQLite from build_tables.py, safe to delete (not in git)
data/processed/    cleaned tables, sample, split.csv per dataset       (not in git)
src/               the scripts above
notebooks/         00_clean_data (same as build_tables.py), 01_explore_data
results/<dataset>/ one folder per method: method<N>_<model>_<top-down|bottom-up>/
                   pilots/ holds tests and rejected designs            (not in git)
reports/           progress reports
```
