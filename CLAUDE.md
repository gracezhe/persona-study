# persona-study

Grace's study: customer personas from Amazon Reviews 2023 (Beauty_and_Personal_Care),
comparing Quail AI functions with classic clustering. Part of her Quail research with
Prof. Shreya Shankar (Full Stack Data Lab).

## Start of every session

1. Read `../quail-brain/wiki/index.md` and `../quail-brain/wiki/next-steps.md`.
   That wiki is the shared memory between Claude Code and the Claude project.
2. Read `../quail-brain/raw/2026-12-04-data-analysis-preferences.md` and follow it
   (formatted display() tables, readable labels, simple pandas/scikit-learn code,
   join and reconciliation checks, fair baselines).
3. At the end of a session, update the wiki pages you touched and add a dated line to
   `../quail-brain/wiki/log.md`, following `../quail-brain/CLAUDE.md`.

## Layout

- `data/raw/`: downloads. Never edit. `data/interim/`: scratch SQLite, safe to delete.
  `data/processed/<category>/`: customers.csv, reviews.csv, sample_*.csv, profile.md.
  `data/` is not in git.
- `notebooks/00_clean_data.ipynb`: raw files to tables, step by step. Settings in step 0
  (currently MIN_REVIEWS=3, SAMPLE_SIZE=10_000, SEED=0).
- `notebooks/01_explore_data.ipynb`: explores the sample tables.
- `src/build_tables.py`: same cleaning as 00, as one command.
  `src/kmeans_baseline.py`: TF-IDF or sentence-embedding k-means baseline.
  `src/run_notebooks.py`: runs 00 then 01 and saves outputs.
  `src/make_split.py`: writes `data/processed/<category>/split.csv` (dev/test, seed
  2026). Every method reads customer IDs from it.
  `src/quail_personas.py` + `src/personas.json`: Quail runs on Modal (LEK personas).
- `results/<category>/<method>/`: outputs.

## Rules

- Windows. `.venv` is Python 3.12.10; activate it first (`.venv\Scripts\activate`).
- Smart App Control blocks some new package builds. Keep the pins in
  `requirements.txt`; if an import fails with "An Application Control policy has
  blocked this file", try an older version. Don't change that setting.
- CSV only: Smart App Control blocks pyarrow (Parquet).
- Commit messages: Conventional Commits (`feat:`, `fix:`, `build:`, `docs:`, `chore:`).
- Don't copy the LEK report text (`domain expertise/`, not in git) into chat or files.
- Full tables are GBs. Explore on the sample; use DuckDB or streaming for full tables.
- `../quail` is a read-only clone of Quail. Never edit, commit or push there.
- Text other people will read (RFC, messages to Shreya) must be written by Grace, per the
  lab's AI policy. Give feedback and notes, not drafted prose.
- Never commit data files, `.venv`, or secrets.
