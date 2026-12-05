"""Quail personas: label each customer's review history with Quail AI functions, on Modal.

Quail needs an NVIDIA GPU and Python 3.12, so the SQL runs on a rented H100 on Modal.
This laptop only reads the CSV, sends the rows, and writes the results.

Run from the project folder (persona-study) with .venv active:

    modal run src/quail_personas.py --mode smoke
    modal run src/quail_personas.py --mode classify --limit 200
    modal run src/quail_personas.py --mode classify
    modal run src/quail_personas.py --mode classify --backend stock_vllm
    modal run src/quail_personas.py --mode discover --limit 500
    modal run src/quail_personas.py --mode classify --keep-tags     # extra: with tags

Modes:
    smoke     the README example on three made-up reviews. Checks that Modal and Quail work.
    classify  AI.CLASSIFY each customer into one persona from src/personas.json
              (the predefined method).
    discover  AI.MAP a short free-text persona for each customer (the discovered method,
              first half: group these phrases into labels by hand, then classify).

Outputs go to results/<dataset>/quail_<mode>_<backend>[_tags]/:

    assignments.csv   user_id, persona (classify) or user_id, description (discover)
    report.json       Quail's run report: wall_s, boot_s, fresh/cached tokens, usd_per_query,
                      plus the settings, row counts and the Modal round-trip time
    plan.txt          the measured plan (result.explain())

Same model and SQL for --backend quail and --backend stock_vllm, so the answers should match
and only time, tokens and cost differ.

By default the [date | brand | $price | stars] tags are removed, as kmeans_baseline.py
removes them, so every method reads the same text: each review's title and body, oldest
first. --keep-tags keeps them for the extra "Quail + tags" run, which measures how much
brand, price and stars add. Histories longer than --max-words (counted after any tags are
removed) are cut to their first --max-words words, i.e. the oldest reviews; report.json
says how many were cut.
"""
import csv
import json
import os
import re
import sys
import time

import modal

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CSV = "data/processed/beauty_and_personal_care/sample_customers.csv"
QUAIL_VERSION = "quail-engine"  # pin a version (e.g. "quail-engine==X.Y.Z") once one works
# Same pattern as kmeans_baseline.TAG. Not imported from there: Modal runs this file in a
# container without scikit-learn.
TAG = re.compile(r"^\[[^\]]*\]\s*", re.M)

TASK = ("Each document is one Amazon customer's beauty and personal care reviews, oldest first. "
        "Choose the shopping persona that best describes this customer across all reviews.")
TASK_WITH_TAGS = TASK.replace("oldest first. ",
                              "oldest first. Each review starts with [date | brand | price | stars]. ")
DISCOVER = ("Read all of this customer's reviews. In one short phrase (at most 12 words), "
            "describe what kind of shopper they are: what they care about when buying. "
            "Do not name specific products or brands.")

# ---------------------------------------------------------------- Modal setup
app = modal.App("persona-study-quail")
hf_cache = modal.Volume.from_name("quail-hf-cache", create_if_missing=True)
kernel_cache = modal.Volume.from_name("quail-kernel-cache", create_if_missing=True)
image = (modal.Image.from_registry("nvidia/cuda:13.0.1-devel-ubuntu24.04", add_python="3.12")
         .entrypoint([])
         .pip_install(QUAIL_VERSION, "hf-transfer")
         .env({"HF_HUB_ENABLE_HF_TRANSFER": "1",
               "QUAIL_CACHE_DIR": "/root/.cache/kernels",
               "VLLM_CACHE_ROOT": "/root/.cache/kernels/vllm"}))


def sql_text(s):
    """Quote a Python string as a SQL string literal."""
    return "'" + s.replace("'", "''") + "'"


def build_sql(mode, personas, task=TASK):
    if mode == "smoke":
        return """
            SELECT r.id AS id, AI.CLASSIFY(r.body, ['praise', 'complaint']) AS kind
            FROM reviews r"""
    if mode == "classify":
        # Quail allows label descriptions of at most 25 words, and the LEK definitions are
        # longer. So the labels go in bare, and every full definition goes in
        # task_description, which has no length limit. Methods 3 and 4 both use this form.
        labels = ", ".join(sql_text(p["label"]) for p in personas)
        task = task + "\n\nPersonas:\n" + "\n".join(f"- {p['label']}: {p['description']}"
                                                    for p in personas)
        return f"""
            SELECT c.id AS user_id,
                   AI.CLASSIFY(c.history, [{labels}],
                               {{'task_description': {sql_text(task)}}}) AS persona
            FROM customers c"""
    if mode == "discover":
        return f"""
            SELECT c.id AS user_id, AI.MAP(c.history, {sql_text(DISCOVER)}, 32) AS description
            FROM customers c"""
    raise ValueError(f"unknown mode: {mode}")


@app.function(image=image, gpu="H100!", timeout=3 * 3600, memory=65_536,
              volumes={"/root/.cache/huggingface": hf_cache, "/root/.cache/kernels": kernel_cache})
def run_on_gpu(sql, rows, table, model, backend):
    """Run one query on the GPU. Return (result rows, report, plan text)."""
    import pyarrow as pa
    import quail

    data = pa.table({k: [r[k] for r in rows] for k in rows[0]})
    config = quail.EngineConfig(model=model, device="h100-sxm", backend=backend)
    with quail.Session(config=config) as session:
        session.register(table, quail.DocumentProvider.from_table(data, id_col="id"))
        query = session.sql(sql)
        print(query.explain(), flush=True)
        result = query.run()
        out = result.collect().to_pylist()
        report, plan = result.report, str(result.explain())
    hf_cache.commit()
    kernel_cache.commit()
    return out, json.loads(json.dumps(report, default=str)), plan


def load_customers(path, limit, max_words, keep_tags=False):
    """Return (rows, n_cut): rows of {id, history} from a customers csv, in file order."""
    csv.field_size_limit(min(sys.maxsize, 2**31 - 1))
    rows, n_cut = [], 0
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            history = r["history"] if keep_tags else TAG.sub("", r["history"])
            words = history.split(" ")
            if len(words) > max_words:
                n_cut += 1
                words = words[:max_words]
            rows.append({"id": r["user_id"], "history": " ".join(words)})
            if limit and len(rows) == limit:
                break
    return rows, n_cut


@app.local_entrypoint()
def main(mode: str = "smoke", customers_csv: str = DEFAULT_CSV, limit: int = 0,
         model: str = "qwen3-4b-fp8", backend: str = "quail", max_words: int = 3000,
         personas_json: str = "src/personas.json", keep_tags: bool = False):
    personas, n_cut = None, 0
    if mode == "smoke":
        table, rows = "reviews", [
            {"id": "r1", "body": "The ending was perfect and the cast was great."},
            {"id": "r2", "body": "Too long, and the ending made no sense."},
            {"id": "r3", "body": "Great music, but I want my money back."}]
    else:
        table = "customers"
        rows, n_cut = load_customers(customers_csv, limit, max_words, keep_tags)
        if mode == "classify":
            personas = json.load(open(personas_json, encoding="utf-8"))
            labels = [p["label"] for p in personas]
            assert len({l.lower() for l in labels}) == len(labels), "labels must differ by more than case"
    sql = build_sql(mode, personas, TASK_WITH_TAGS if keep_tags else TASK)
    print(f"{mode}: {len(rows):,} rows, model {model}, backend {backend}, "
          f"tags {'kept' if keep_tags else 'removed'}")

    t0 = time.time()
    out, report, plan = run_on_gpu.remote(sql, rows, table, model, backend)
    round_trip_s = time.time() - t0

    # reconciliation: every customer sent should come back exactly once
    sent = [r["id"] for r in rows]
    got = [r.get("user_id", r.get("id")) for r in out]
    missing, dupes = set(sent) - set(got), len(got) - len(set(got))
    print(f"sent {len(sent):,}, got {len(got):,} rows back, {len(missing):,} missing, {dupes:,} duplicates")

    dataset = "smoke" if mode == "smoke" else os.path.basename(os.path.dirname(os.path.abspath(customers_csv)))
    folder = os.path.join(ROOT, "results", dataset, f"quail_{mode}_{backend}"
                          + ("_tags" if keep_tags and mode != "smoke" else "")
                          + (f"_n{limit}" if limit else ""))
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "assignments.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]) if out else ["user_id"])
        w.writeheader()
        w.writerows(out)
    report |= {"mode": mode, "model": model, "backend": backend, "rows_sent": len(sent),
               "rows_returned": len(got), "rows_missing": len(missing), "duplicate_rows": dupes,
               "histories_cut": n_cut, "max_words": max_words, "keep_tags": keep_tags,
               "modal_round_trip_s": round_trip_s,
               "sql": sql, "personas": personas}
    with open(os.path.join(folder, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    with open(os.path.join(folder, "plan.txt"), "w", encoding="utf-8") as f:
        f.write(plan)

    print(plan)
    for key in ("wall_s", "boot_s", "fresh_tokens", "cached_tokens", "usd_per_query"):
        print(f"{key}: {report.get(key)}")
    print(f"Modal round trip: {round_trip_s:.0f} s (includes container start and model load)")
    print(f"wrote {folder}")
