"""Build two Quail-ready tables from Amazon Reviews 2023.

    reviews    one row per review: review_id, user_id, product_id, rating, brand, price,
               date, verified_purchase, helpful_vote, title, text
    customers  one row per customer: user_id, num_reviews, history_words, history
               (history = all their reviews in one large text cell, each review tagged
                with its own date | brand | price | rating)

Run on your laptop (needs internet). Standard library only; writes Parquet if pyarrow
is installed, otherwise CSV.

Run from the project folder (persona-study):

    py src/build_tables.py --category All_Beauty --min-reviews 3 --format csv                 # pilot
    py src/build_tables.py --category Beauty_and_Personal_Care --min-reviews 5 --format csv   # full

Exact duplicate reviews (same customer, product, time, title and text) are kept once.

Big categories are handled on disk (a SQLite file), not in memory. Needs free disk space
of roughly 3x the downloaded .gz size. Re-running reuses the downloads and the database.

Paths (relative to the project folder, wherever you run from):
    data/raw/<category>.jsonl.gz, data/raw/meta_<category>.jsonl.gz   downloads
    data/interim/<category>.sqlite                                     scratch, safe to delete
    data/processed/<category in lower case>/                           outputs below

Outputs:
    reviews.(parquet|csv), customers.(parquet|csv)      only customers with >= --min-reviews
    sample_reviews.*, sample_customers.*                 --sample random customers, to try first
    profile.md                                           numbers for the RFC data section
"""
import argparse
import csv
import gzip
import html
import json
import os
import random
import re
import sqlite3
import sys
import urllib.request
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
INTERIM = os.path.join(ROOT, "data", "interim")
PROCESSED = os.path.join(ROOT, "data", "processed")

BASE = "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw"
WORDS_TO_TOKENS = 1.33  # rough English words -> LLM tokens

REVIEW_COLS = ["review_id", "user_id", "product_id", "rating", "brand", "price", "date",
               "verified_purchase", "helpful_vote", "title", "text"]
CUSTOMER_COLS = ["user_id", "num_reviews", "history_words", "history"]
BR = re.compile(r"<br\s*/?>", re.I)  # HTML line breaks in titles and text become newlines


def clean_html(s):
    """Turn <br /> into newlines and HTML codes such as &#34; into characters."""
    return html.unescape(BR.sub("\n", s))

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))


# ---------------------------------------------------------------- helpers
def download(url, path):
    if os.path.exists(path):
        print(f"already have {path}")
        return path
    print(f"downloading {url} ...")
    tmp = path + ".part"
    urllib.request.urlretrieve(url, tmp)
    os.replace(tmp, path)
    return path


def read_jsonl_gz(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def parse_price(p):
    try:
        v = float(str(p).replace("$", "").replace(",", ""))
        return v if v > 0 else None
    except (TypeError, ValueError):
        return None


def to_date(ms):
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d") if ms else None


def pct(sorted_vals, q):
    if not sorted_vals:
        return None
    k = (len(sorted_vals) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(sorted_vals) - 1)
    return round(sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo), 1)


def dist(vals):
    s = sorted(vals)
    if not s:
        return "n/a"
    return (f"mean {sum(s) / len(s):,.0f} | median {pct(s, .5):,} | p90 {pct(s, .9):,} | "
            f"p99 {pct(s, .99):,} | max {s[-1]:,}")


class TableWriter:
    """Streams rows to Parquet (if pyarrow is installed) or CSV."""

    def __init__(self, path_no_ext, cols, fmt):
        self.cols, self.fmt, self.buf = cols, fmt, []
        self.path = f"{path_no_ext}.{fmt}"
        if fmt == "parquet":
            import pyarrow as pa
            import pyarrow.parquet as pq
            self.pa = pa
            types = {"review_id": pa.int64(), "rating": pa.float64(), "price": pa.float64(),
                     "verified_purchase": pa.bool_(), "helpful_vote": pa.int64(),
                     "num_reviews": pa.int64(), "history_words": pa.int64()}
            self.schema = pa.schema([(c, types.get(c, pa.string())) for c in cols])
            self.w = pq.ParquetWriter(self.path, self.schema)
        else:
            self.f = open(self.path, "w", newline="", encoding="utf-8")
            self.w = csv.writer(self.f)
            self.w.writerow(cols)

    def write(self, row):
        if self.fmt == "parquet":
            self.buf.append(row)
            if len(self.buf) >= 50_000:
                self.flush()
        else:
            self.w.writerow(row)

    def flush(self):
        if self.fmt == "parquet" and self.buf:
            cols = list(zip(*self.buf))
            self.w.write_table(self.pa.table(
                {c: list(v) for c, v in zip(self.cols, cols)}, schema=self.schema))
            self.buf = []

    def close(self):
        self.flush()
        (self.w if self.fmt == "parquet" else self.f).close()


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    # defaults match notebook 00's settings (step 0)
    ap.add_argument("--category", default="Beauty_and_Personal_Care")
    ap.add_argument("--min-reviews", type=int, default=3)
    ap.add_argument("--max-history-reviews", type=int, default=40,
                    help="most recent N reviews go into a customer's history cell")
    ap.add_argument("--no-stars", action="store_true",
                    help="leave star ratings out of the history text")
    ap.add_argument("--sample", type=int, default=10_000, help="customers in the sample tables")
    ap.add_argument("--format", choices=["parquet", "csv"], default=None)
    ap.add_argument("--reviews", help="path to an already-downloaded reviews .jsonl.gz")
    ap.add_argument("--meta", help="path to an already-downloaded meta .jsonl.gz")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    fmt = a.format
    if fmt is None:
        try:
            import pyarrow  # noqa: F401
            fmt = "parquet"
        except ImportError:
            fmt = "csv"

    out = os.path.join(PROCESSED, a.category.lower())
    for d in (RAW, INTERIM, out):
        os.makedirs(d, exist_ok=True)
    rev_path = a.reviews or download(f"{BASE}/review_categories/{a.category}.jsonl.gz",
                                     os.path.join(RAW, f"{a.category}.jsonl.gz"))
    meta_path = a.meta or download(f"{BASE}/meta_categories/meta_{a.category}.jsonl.gz",
                                   os.path.join(RAW, f"meta_{a.category}.jsonl.gz"))

    db_path = os.path.join(INTERIM, f"{a.category.lower()}.sqlite")
    db = sqlite3.connect(db_path)
    db.execute("PRAGMA journal_mode=OFF")
    db.execute("PRAGMA synchronous=OFF")
    loaded = db.execute("SELECT name FROM sqlite_master WHERE name='reviews'").fetchone()

    if not loaded:
        print("loading product metadata ...")
        db.execute("CREATE TABLE products (product_id TEXT PRIMARY KEY, brand TEXT, price REAL)")
        db.executemany(
            "INSERT OR REPLACE INTO products VALUES (?,?,?)",
            ((m.get("parent_asin"), (m.get("store") or "").strip() or None, parse_price(m.get("price")))
             for m in read_jsonl_gz(meta_path)))
        print("loading reviews (one pass, on disk) ...")
        db.execute("""CREATE TABLE raw (review_id INTEGER PRIMARY KEY, user_id TEXT, product_id TEXT,
                      rating REAL, ts INTEGER, verified INTEGER, helpful INTEGER, title TEXT, text TEXT)""")

        def rows():
            for i, r in enumerate(read_jsonl_gz(rev_path)):
                if i and i % 1_000_000 == 0:
                    print(f"  {i:,} reviews")
                yield (i, r.get("user_id"), r.get("parent_asin"), r.get("rating"), r.get("timestamp"),
                       int(bool(r.get("verified_purchase"))), r.get("helpful_vote") or 0,
                       r.get("title") or "", r.get("text") or "")
        db.executemany("INSERT INTO raw VALUES (?,?,?,?,?,?,?,?,?)", rows())
        print("indexing ...")
        db.execute("CREATE INDEX raw_user ON raw(user_id, ts)")
        db.execute("CREATE TABLE reviews AS SELECT 1 AS done")  # marks the load as finished
        db.commit()
    else:
        print(f"reusing loaded data in {db_path}")

    # ---- keep one copy of each exact duplicate review; everything below reads rev, not raw
    print("dropping exact duplicate reviews ...")
    db.execute("DROP TABLE IF EXISTS uniq")
    db.execute("CREATE TABLE uniq (review_id INTEGER PRIMARY KEY)")
    db.execute("INSERT INTO uniq SELECT MIN(review_id) FROM raw "
               "GROUP BY user_id, product_id, ts, title, text")
    db.execute("CREATE TEMP VIEW rev AS SELECT r.* FROM raw r JOIN uniq u ON u.review_id = r.review_id")
    n_raw = db.execute("SELECT COUNT(*) FROM raw").fetchone()[0]
    n_dups = n_raw - db.execute("SELECT COUNT(*) FROM uniq").fetchone()[0]
    print(f"  dropped {n_dups:,} of {n_raw:,}")

    # ---- which customers to keep
    db.execute("DROP TABLE IF EXISTS kept")
    db.execute("CREATE TABLE kept AS SELECT user_id, COUNT(*) AS n FROM rev "
               "GROUP BY user_id HAVING COUNT(*) >= ?", (a.min_reviews,))
    db.execute("CREATE INDEX kept_user ON kept(user_id)")
    kept_ids = [u for (u,) in db.execute("SELECT user_id FROM kept")]
    sample_ids = set(random.Random(a.seed).sample(kept_ids, min(a.sample, len(kept_ids))))
    print(f"building tables for {len(kept_ids):,} customers ...")

    rw = TableWriter(f"{out}/reviews", REVIEW_COLS, fmt)
    cw = TableWriter(f"{out}/customers", CUSTOMER_COLS, fmt)
    srw = TableWriter(f"{out}/sample_reviews", REVIEW_COLS, fmt)
    scw = TableWriter(f"{out}/sample_customers", CUSTOMER_COLS, fmt)

    history_words, review_words = [], []

    def finish(user, revs):
        shown = revs[-a.max_history_reviews:]
        parts = []
        for r in shown:
            tag = [r[6] or "no date", r[4] or "unknown brand",
                   f"${r[5]:.2f}" if r[5] is not None else "no price"]
            if not a.no_stars and r[3] is not None:
                tag.append(f"{r[3]:g} stars")
            parts.append(f"[{' | '.join(tag)}] {r[9]}\n{r[10]}")
        history = "\n\n".join(parts)
        hw = len(history.split())
        history_words.append(hw)
        row = (user, len(revs), hw, history)
        cw.write(row)
        if user in sample_ids:
            scw.write(row)

    cur_user, cur = None, []
    q = db.execute("""SELECT r.review_id, r.user_id, r.product_id, r.rating, p.brand, p.price,
                             r.ts, r.verified, r.helpful, r.title, r.text
                      FROM rev r JOIN kept k ON k.user_id = r.user_id
                      LEFT JOIN products p ON p.product_id = r.product_id
                      ORDER BY r.user_id, r.ts""")
    for (rid, user, pid, rating, brand, price, ts, ver, helpful, title, text) in q:
        title, text = clean_html(title), clean_html(text)
        row = (rid, user, pid, rating, brand, price, to_date(ts), bool(ver), helpful, title, text)
        rw.write(row)
        if user in sample_ids:
            srw.write(row)
        review_words.append(len(text.split()))
        if user != cur_user:
            if cur:
                finish(cur_user, cur)
            cur_user, cur = user, []
        cur.append(row)
    if cur:
        finish(cur_user, cur)
    for w in (rw, cw, srw, scw):
        w.close()

    # ---- profile
    tot_reviews, tot_users, tot_products = db.execute(
        "SELECT COUNT(*), COUNT(DISTINCT user_id), COUNT(DISTINCT product_id) FROM rev").fetchone()
    n_meta = db.execute("SELECT COUNT(*) FROM products").fetchone()[0]
    per_user = sorted(n for (n,) in db.execute("SELECT COUNT(*) FROM rev GROUP BY user_id"))
    ratings = dict(db.execute("SELECT rating, COUNT(*) FROM rev GROUP BY rating ORDER BY rating"))
    miss_brand, miss_price = db.execute(
        "SELECT AVG(p.brand IS NULL), AVG(p.price IS NULL) FROM rev r "
        "LEFT JOIN products p ON p.product_id = r.product_id").fetchone()
    empty_text, verified = db.execute(
        "SELECT AVG(TRIM(text) = ''), AVG(verified) FROM rev").fetchone()
    tokens = [int(w * WORDS_TO_TOKENS) for w in history_words]
    L = [f"# Profile: {a.category}", "",
         "## All reviews in the category (exact duplicates removed)",
         f"- exact duplicate reviews dropped: {n_dups:,} of {n_raw:,} ({n_dups / n_raw:.1%})",
         f"- reviews {tot_reviews:,} | customers {tot_users:,} | products reviewed {tot_products:,} "
         f"| products in metadata {n_meta:,}",
         f"- reviews per customer: {dist(per_user)}",
         f"- customers with >=3 / >=5 / >=10 reviews: {sum(x >= 3 for x in per_user):,} / "
         f"{sum(x >= 5 for x in per_user):,} / {sum(x >= 10 for x in per_user):,}",
         f"- ratings: {ratings}",
         f"- verified purchase {verified:.1%} | empty text {empty_text:.1%} | "
         f"no brand {miss_brand:.1%} | no price {miss_price:.1%}",
         "",
         f"## Output tables (customers with >= {a.min_reviews} reviews)",
         f"- customers rows: {len(history_words):,} | reviews rows: {len(review_words):,}",
         f"- words per review: {dist(review_words)}",
         f"- history cell, est. tokens (latest {a.max_history_reviews} reviews): {dist(tokens)}",
         f"- total tokens for one LLM pass over all history cells: {sum(tokens):,}",
         f"- history cells over 8K / 32K tokens: {sum(t > 8000 for t in tokens):,} / "
         f"{sum(t > 32000 for t in tokens):,}",
         f"- sample tables: {len(sample_ids):,} customers",
         f"- format: {fmt}"]
    with open(f"{out}/profile.md", "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nwrote tables + profile.md to {out}  ({db_path} can be deleted when you're done)")


if __name__ == "__main__":
    main()
