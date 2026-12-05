"""Quail personas: label each customer's review history with Quail AI functions, on Modal.

Quail needs an NVIDIA GPU and Python 3.12, so the SQL runs on a rented H100 on Modal.
This laptop only reads the CSV, sends the rows, and writes the results.

Run from the project folder (persona-study) with .venv active:

    modal run src/quail_personas.py --mode smoke
    modal run src/quail_personas.py --mode classify --role dev --sample 200   # cost check
    modal run src/quail_personas.py --mode discover --role dev                # Method 4, all dev
    modal run src/quail_personas.py --mode classify --role all
    modal run src/quail_personas.py --mode classify --role all --repeats 3    # Quail vs vLLM
    modal run src/quail_personas.py --mode classify --keep-tags               # extra: with tags

Customers come from split.csv (next to --customers-csv): --role dev | test | all, and
--sample N draws N of them at random (--seed, IDs sorted first, so it is repeatable).

--repeats R runs the same query on quail and stock_vllm R times each, alternating order
(R=2: quail, vllm, vllm, quail), and writes timings.csv with wall_s, boot_s and boot_kind
(cold/warm) per run, failures included, plus how many answers differ from the first quail run.

Modes:
    smoke     the README example on three made-up reviews. Checks that Modal and Quail work.
    classify  AI.CLASSIFY each customer into one persona from src/personas.json
              (the predefined method).
    discover  AI.MAP a short free-text persona for each customer (the discovered method,
              first half: group these phrases into labels by hand, then classify).

Outputs go to results/<dataset>/<method folder>/<run folder>/:

    method folder   method3_quail_top-down    classify with the LEK personas (--method 3, default)
                    method4_quail_bottom-up   discover, and classify with the discovered
                                              personas (--method 4)
    run folder      <mode>[_old-prompt][_tags]_<role>[_n<N>][_vllm], or benchmark_<role>[_n<N>]
                    e.g. discover_dev, classify_dev_n200, classify_all_vllm

--pilot sends a run to results/<dataset>/pilots/<method folder>/ instead: tests and setup
checks that are not part of the experiment (that folder is not in git). Smoke runs always go
to pilots/.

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
import random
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
# Discover instructions, by version (--prompt). "old" ran in the 2026-12-05 pilot; "new"
# (Grace, 2026-12-05) adds buying intent and allows 15 words. Keep old ones for comparison.
DISCOVER = {
    "old": ("Read all of this customer's reviews. In one short phrase (at most 12 words), "
            "describe what kind of shopper they are: what they care about when buying. "
            "Do not name specific products or brands."),
    "new": ("Read all of this customer's reviews. In one short phrase (at most 15 words), "
            "describe what kind of shopper they are: what they care about and their intent "
            "when buying. "
            "Do not name specific products or brands."),
}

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


def build_sql(mode, personas, task=TASK, prompt="new"):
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
            SELECT c.id AS user_id, AI.MAP(c.history, {sql_text(DISCOVER[prompt])}, 32) AS description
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


def pick_ids(split_csv, role, sample, seed):
    """Return the sorted customer IDs for a role in split.csv ('dev', 'test' or 'all').

    sample > 0 draws that many IDs at random (seeded) from the role. IDs are sorted
    before drawing, so the same seed always gives the same customers.
    """
    with open(split_csv, encoding="utf-8") as f:
        ids = sorted(r["user_id"] for r in csv.DictReader(f) if role == "all" or r["role"] == role)
    if not ids:
        raise ValueError(f"no customers with role {role!r} in {split_csv}")
    if sample:
        ids = sorted(random.Random(seed).sample(ids, sample))
    return ids


def load_customers(path, ids, max_words, keep_tags=False):
    """Return (rows, n_cut): rows of {id, history} for the given IDs, in ID order."""
    csv.field_size_limit(min(sys.maxsize, 2**31 - 1))
    wanted, found, n_cut = set(ids), {}, 0
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["user_id"] not in wanted:
                continue
            history = r["history"] if keep_tags else TAG.sub("", r["history"])
            words = history.split(" ")
            if len(words) > max_words:
                n_cut += 1
                words = words[:max_words]
            found[r["user_id"]] = " ".join(words)
    missing = wanted - set(found)
    assert not missing, f"{len(missing)} IDs from split.csv are not in {path}, e.g. {next(iter(missing))}"
    return [{"id": u, "history": found[u]} for u in ids], n_cut


def write_csv(path, rows, fields=None):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields or (list(rows[0]) if rows else ["user_id"]))
        w.writeheader()
        w.writerows(rows)


def reconcile(rows, out):
    """Check every customer sent came back exactly once. Return (n_missing, n_duplicates)."""
    sent = [r["id"] for r in rows]
    got = [r.get("user_id", r.get("id")) for r in out]
    missing, dupes = len(set(sent) - set(got)), len(got) - len(set(got))
    print(f"sent {len(sent):,}, got {len(got):,} rows back, {missing:,} missing, {dupes:,} duplicates")
    return missing, dupes


METHOD_FOLDERS = {3: "method3_quail_top-down", 4: "method4_quail_bottom-up"}


def results_folder(customers_csv, mode, method, pilot):
    """Return results/<dataset>/<method folder>, or .../pilots/<method folder> for a pilot."""
    dataset = os.path.basename(os.path.dirname(os.path.abspath(customers_csv)))
    if mode == "smoke":
        return os.path.join(ROOT, "results", dataset, "pilots")
    if mode == "discover":
        method = 4
    assert method in METHOD_FOLDERS, f"--method must be one of {list(METHOD_FOLDERS)}"
    return os.path.join(ROOT, "results", dataset, *(["pilots"] if pilot else []),
                        METHOD_FOLDERS[method])


@app.local_entrypoint()
def main(mode: str = "smoke", customers_csv: str = DEFAULT_CSV, role: str = "dev",
         sample: int = 0, seed: int = 0, model: str = "qwen3-4b-fp8", backend: str = "quail",
         max_words: int = 3000, personas_json: str = "src/personas.json",
         keep_tags: bool = False, repeats: int = 0, prompt: str = "new", method: int = 3,
         pilot: bool = False):
    personas, n_cut = None, 0
    if mode == "smoke":
        table, rows = "reviews", [
            {"id": "r1", "body": "The ending was perfect and the cast was great."},
            {"id": "r2", "body": "Too long, and the ending made no sense."},
            {"id": "r3", "body": "Great music, but I want my money back."}]
    else:
        table = "customers"
        split_csv = os.path.join(os.path.dirname(customers_csv), "split.csv")
        ids = pick_ids(split_csv, role, sample, seed)
        rows, n_cut = load_customers(customers_csv, ids, max_words, keep_tags)
        if mode == "classify":
            personas = json.load(open(personas_json, encoding="utf-8"))
            labels = [p["label"] for p in personas]
            assert len({l.lower() for l in labels}) == len(labels), "labels must differ by more than case"
    assert prompt in DISCOVER, f"--prompt must be one of {list(DISCOVER)}"
    sql = build_sql(mode, personas, TASK_WITH_TAGS if keep_tags else TASK, prompt)

    base = results_folder(customers_csv, mode, method, pilot)
    name = "smoke" if mode == "smoke" else (
        mode + ("_old-prompt" if mode == "discover" and prompt == "old" else "")
        + ("_tags" if keep_tags else "") + f"_{role}" + (f"_n{sample}" if sample else ""))
    settings = {"mode": mode, "method": 4 if mode == "discover" else method, "pilot": pilot,
                "model": model, "role": role, "sample": sample, "seed": seed,
                "rows_sent": len(rows), "histories_cut": n_cut, "max_words": max_words,
                "keep_tags": keep_tags, "prompt": prompt if mode == "discover" else None,
                "sql": sql, "personas": personas}
    print(f"{mode}: {len(rows):,} customers ({role}), model {model}, "
          f"tags {'kept' if keep_tags else 'removed'}")

    if repeats:
        bench_name = "benchmark" + name[len(mode):].replace("_old-prompt", "")
        benchmark(rows, sql, table, model, repeats, os.path.join(base, bench_name), settings)
        return

    t0 = time.time()
    out, report, plan = run_on_gpu.remote(sql, rows, table, model, backend)
    round_trip_s = time.time() - t0
    missing, dupes = reconcile(rows, out)

    folder = os.path.join(base, name + ("_vllm" if backend == "stock_vllm" else "")
                          + ("" if backend in ("quail", "stock_vllm") else f"_{backend}"))
    os.makedirs(folder, exist_ok=True)
    write_csv(os.path.join(folder, "assignments.csv"), out)
    report |= settings | {"backend": backend, "rows_returned": len(out), "rows_missing": missing,
                          "duplicate_rows": dupes, "modal_round_trip_s": round_trip_s}
    with open(os.path.join(folder, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    with open(os.path.join(folder, "plan.txt"), "w", encoding="utf-8") as f:
        f.write(plan)

    print(plan)
    for key in ("wall_s", "boot_s", "boot_kind", "fresh_tokens", "cached_tokens", "usd_per_query"):
        print(f"{key}: {report.get(key)}")
    print(f"Modal round trip: {round_trip_s:.0f} s (includes container start and model load)")
    print(f"wrote {folder}")


def benchmark(rows, sql, table, model, repeats, folder, settings):
    """Run the same query on quail and stock_vllm, `repeats` times each, alternating order.

    Order is A B, B A, A B, ... (so repeats=2 gives quail, vllm, vllm, quail): neither
    backend always goes first, when caches are coldest. Every run is saved, with Quail's
    boot_kind (cold/warm), so cold and warm times can be reported apart. Answers are
    compared with the first quail run.
    """
    backends = ["quail", "stock_vllm"]
    order = [b for r in range(repeats) for b in (backends if r % 2 == 0 else backends[::-1])]
    os.makedirs(folder, exist_ok=True)
    print(f"benchmark order: {', '.join(order)}")

    timings, reference = [], None
    for run, backend in enumerate(order, 1):
        t0 = time.time()
        try:
            out, report, plan = run_on_gpu.remote(sql, rows, table, model, backend)
        except Exception as e:  # keep failed runs in the table, don't stop the benchmark
            print(f"run {run} ({backend}) failed: {e}")
            timings.append({"run": run, "backend": backend, "status": f"failed: {e}"[:200]})
            continue
        round_trip_s = time.time() - t0
        missing, dupes = reconcile(rows, out)
        write_csv(os.path.join(folder, f"run{run}_{backend}.csv"), out)
        answers = {r["user_id"]: r.get("persona", r.get("description")) for r in out}
        if reference is None and backend == "quail":
            reference = answers
        differ = (sum(answers.get(u) != a for u, a in reference.items())
                  if reference is not None else None)
        timings.append({"run": run, "backend": backend, "status": "ok",
                        "boot_kind": report.get("boot_kind"), "boot_s": report.get("boot_s"),
                        "wall_s": report.get("wall_s"), "fresh_tokens": report.get("fresh_tokens"),
                        "cached_tokens": report.get("cached_tokens"),
                        "usd_per_query": report.get("usd_per_query"),
                        "rows_returned": len(out), "rows_missing": missing, "duplicate_rows": dupes,
                        "answers_differ_from_first_quail": differ,
                        "modal_round_trip_s": round(round_trip_s, 1)})
        with open(os.path.join(folder, f"run{run}_{backend}_report.json"), "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"run {run} {backend}: wall_s {report.get('wall_s')}, boot_s {report.get('boot_s')} "
              f"({report.get('boot_kind')})")

    fields = ["run", "backend", "status", "boot_kind", "boot_s", "wall_s", "fresh_tokens",
              "cached_tokens", "usd_per_query", "rows_returned", "rows_missing", "duplicate_rows",
              "answers_differ_from_first_quail", "modal_round_trip_s"]
    write_csv(os.path.join(folder, "timings.csv"), timings, fields)
    with open(os.path.join(folder, "settings.json"), "w", encoding="utf-8") as f:
        json.dump(settings | {"order": order}, f, indent=2)
    print(f"wrote {folder}")
