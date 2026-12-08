"""Quail personas: every Quail run in the study (Methods 2, 3 and 4, and the benchmark), on Modal.

Quail needs an NVIDIA GPU and Python 3.12, so the SQL runs on a rented H100 on Modal.
This laptop only reads the CSVs, sends the rows, and writes the results.

Why one file for several methods: Modal runs GPU code from one "app" with one container image,
and the Quail methods share most of their code (loading customers from split.csv, running a
query, checking every customer came back, writing the standard output files). Method 1 runs on
the laptop with scikit-learn, so it lives in kmeans_baseline.py instead.

Map of this file (search for the "=====" headings):

    1. Shared settings
    2. Shared: Modal GPU setup              run_on_gpu, run_jobs_on_gpu
    3. Shared helpers                       load customers, check results, parse persona lines
    4. Method 2: name k-means clusters      --mode name
    5. Methods 3 and 4: classify customers  --mode classify --method 3|4
    6. Method 4, step 1: discover           --mode discover
    7. Method 4, step 2: tree merge         --mode tree
    8. Quail vs stock vLLM benchmark        --repeats R
    9. Command-line entry point (main)      reads the options and calls the right section

Only the designs and prompts that were kept are here. Rejected ones (the one-shot merge,
earlier prompt versions) were removed on 2026-12-08; their prompts, SQL and outputs are saved in
results/<dataset>/pilots/, and the code is in git history (commit eefef22 and earlier).

Run from the project folder (persona-study) with .venv active:

    modal run src/quail_personas.py --mode smoke                                # setup check
    modal run src/quail_personas.py --mode name --embed tfidf                   # Method 2 (and --embed minilm)
    modal run src/quail_personas.py --mode classify --method 3 --role all       # Method 3
    modal run src/quail_personas.py --mode discover --role dev                  # Method 4, step 1
    modal run src/quail_personas.py --mode tree                                 # Method 4, step 2
    modal run src/quail_personas.py --mode classify --method 4 --role all \\
        --personas-json results/beauty_and_personal_care/method4_quail_bottom-up/tree_dev_b16_seed2026/personas.json
    modal run src/quail_personas.py --mode classify --method 3 --role all --repeats 3   # benchmark

Customers come from split.csv (next to --customers-csv): --role dev | test | all, and
--sample N draws N of them at random (--seed, IDs sorted first, so it is repeatable).
--pilot sends a run to results/<dataset>/pilots/ instead (tests, not part of the experiment).

Outputs go to results/<dataset>/method<N>_.../<run folder>/. Every finished method writes the
standard assignments.csv + run.json (src/run_record.py); Quail runs also save report.json
(Quail's timing, tokens and cost), plan.txt (the query plan) and raw_output.json (the GPU's
answers, saved before any processing).

By default the [date | brand | $price | stars] tags are removed, as kmeans_baseline.py
removes them, so every method reads the same text. --keep-tags keeps them (planned extra
run). Histories longer than --max-words are cut to their first --max-words words.
"""
import csv
import json
import os
import random
import re
import sys
import time

import modal


# ============================================================================================
# 1. SHARED SETTINGS (all Quail runs)
# ============================================================================================
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CSV = "data/processed/beauty_and_personal_care/sample_customers.csv"
QUAIL_VERSION = "quail-engine"  # pin a version (e.g. "quail-engine==X.Y.Z") once one works
# Same pattern as kmeans_baseline.TAG. Not imported from there: Modal runs this file in a
# container without scikit-learn.
TAG = re.compile(r"^\[[^\]]*\]\s*", re.M)

METHOD_FOLDERS = {3: "method3_quail_top-down", 4: "method4_quail_bottom-up"}
LEK_PERSONAS = "src/personas.json"  # Method 3's list; also the source of the fixed 9th label
NOT_ENOUGH = "Not enough evidence"


# ============================================================================================
# 2. SHARED: MODAL GPU SETUP
# The H100 container with Quail installed. run_on_gpu runs one query; run_jobs_on_gpu
# runs several queries with one model load (used by the tree merge).
# ============================================================================================
app = modal.App("persona-study-quail")
hf_cache = modal.Volume.from_name("quail-hf-cache", create_if_missing=True)
kernel_cache = modal.Volume.from_name("quail-kernel-cache", create_if_missing=True)
image = (modal.Image.from_registry("nvidia/cuda:13.0.1-devel-ubuntu24.04", add_python="3.12")
         .entrypoint([])
         .pip_install(QUAIL_VERSION, "hf-transfer")
         .env({"HF_HUB_ENABLE_HF_TRANSFER": "1",
               "QUAIL_CACHE_DIR": "/root/.cache/kernels",
               "VLLM_CACHE_ROOT": "/root/.cache/kernels/vllm"}))


def rows_to_table(rows):
    """Turn [{column: value}, ...] into a pyarrow table, the format Quail reads."""
    import pyarrow as pa
    columns = {}
    for name in rows[0]:
        columns[name] = []
        for r in rows:
            columns[name].append(r[name])
    return pa.table(columns)


@app.function(image=image, gpu="H100!", timeout=3 * 3600, memory=65_536,
              volumes={"/root/.cache/huggingface": hf_cache, "/root/.cache/kernels": kernel_cache})
def run_on_gpu(sql, rows, table, model, backend):
    """Run one query on the GPU. Return (result rows, report, plan text)."""
    import quail

    config = quail.EngineConfig(model=model, device="h100-sxm", backend=backend)
    with quail.Session(config=config) as session:
        session.register(table, quail.DocumentProvider.from_table(rows_to_table(rows), id_col="id"))
        query = session.sql(sql)
        print(query.explain(), flush=True)
        result = query.run()
        out = result.collect().to_pylist()
        report, plan = result.report, str(result.explain())
    hf_cache.commit()
    kernel_cache.commit()
    # going through JSON turns values JSON can't hold (e.g. dates) into text
    report = json.loads(json.dumps(report, default=str))
    return out, report, plan


@app.function(image=image, gpu="H100!", timeout=3 * 3600, memory=65_536,
              volumes={"/root/.cache/huggingface": hf_cache, "/root/.cache/kernels": kernel_cache})
def run_jobs_on_gpu(jobs, model, explain_only=False):
    """Run several queries in one container (one model load). jobs: [{name, table, sql, rows}].

    Returns per job: rows, Quail's report, estimated and measured plans, and the wall-clock
    time of query.run() measured inside the container (so it excludes container start).
    With explain_only, returns only the estimated plans (the model answers nothing).
    """
    import quail

    t_boot = time.time()
    out = {}
    config = quail.EngineConfig(model=model, device="h100-sxm")
    with quail.Session(config=config) as session:
        for job in jobs:
            session.register(job["table"], quail.DocumentProvider.from_table(rows_to_table(job["rows"]), id_col="id"))
            query = session.sql(job["sql"])
            res = {"plan_estimated": str(query.explain())}
            if not explain_only:
                t0 = time.time()
                result = query.run()
                res["query_wall_clock_s"] = time.time() - t0
                res["rows"] = result.collect().to_pylist()
                res["report"] = json.loads(json.dumps(result.report, default=str))
                res["plan_measured"] = str(result.explain())
            out[job["name"]] = res
            print(f"{job['name']}: done", flush=True)
    out["_session_s"] = time.time() - t_boot
    hf_cache.commit()
    kernel_cache.commit()
    return out


# ============================================================================================
# 3. SHARED HELPERS
# Pick customers from split.csv, load their histories, quote SQL text, check every
# customer came back once, find the output folder, parse 'Name: description' lines,
# and add up Quail's per-step costs.
# ============================================================================================
def sql_text(s):
    """Quote a Python string as a SQL string literal."""
    return "'" + s.replace("'", "''") + "'"


def pick_ids(split_csv, role, sample, seed):
    """Return the sorted customer IDs for a role in split.csv ('dev', 'test' or 'all').

    sample > 0 draws that many IDs at random (seeded) from the role. IDs are sorted
    before drawing, so the same seed always gives the same customers.
    """
    ids = []
    with open(split_csv, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if role == "all" or r["role"] == role:
                ids.append(r["user_id"])
    ids.sort()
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
    rows = []
    for user_id in ids:
        rows.append({"id": user_id, "history": found[user_id]})
    return rows, n_cut


def write_csv(path, rows, fields=None):
    """Write rows (a list of dicts) to a CSV. Columns: `fields`, or the first row's keys."""
    if fields is None:
        fields = list(rows[0]) if rows else ["user_id"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def reconcile(rows, out):
    """Check every customer sent came back exactly once. Return (n_missing, n_duplicates)."""
    sent = []
    for r in rows:
        sent.append(r["id"])
    got = []
    for r in out:
        got.append(r.get("user_id", r.get("id")))
    missing = len(set(sent) - set(got))
    dupes = len(got) - len(set(got))
    print(f"sent {len(sent):,}, got {len(got):,} rows back, {missing:,} missing, {dupes:,} duplicates")
    return missing, dupes


def results_folder(customers_csv, mode, method, pilot):
    """Return results/<dataset>/<method folder>, or .../pilots/<method folder> for a pilot."""
    dataset = os.path.basename(os.path.dirname(os.path.abspath(customers_csv)))
    if mode == "smoke":
        return os.path.join(ROOT, "results", dataset, "pilots")
    if mode == "discover":
        method = 4
    assert method in METHOD_FOLDERS, f"--method must be one of {list(METHOD_FOLDERS)}"
    if pilot:
        return os.path.join(ROOT, "results", dataset, "pilots", METHOD_FOLDERS[method])
    return os.path.join(ROOT, "results", dataset, METHOD_FOLDERS[method])


def not_enough_entry(personas_json):
    """Return [the "Not enough evidence" entry] from a personas file, so every method uses
    Method 3's exact wording for it."""
    found = []
    for p in json.load(open(personas_json, encoding="utf-8")):
        if p["label"] == NOT_ENOUGH:
            found.append(p)
    assert len(found) == 1, f"{personas_json} has no '{NOT_ENOUGH}' label to copy"
    return found


def all_distinct(labels):
    """True if no two labels are the same (ignoring upper and lower case)."""
    seen = set()
    for label in labels:
        seen.add(label.lower())
    return len(seen) == len(labels)


# "Name:" lines that are the model talking, not personas
NOT_PERSONA = {"note", "notes", "summary", "persona", "personas", "name", "description"}
# A persona line: optional bullet or number, a name (2-60 characters), a colon, a description.
PERSONA_LINE = re.compile(r"^[\s\-*\d.)#]*\**\s*([^:*]{2,60}?)\s*\**\s*:\s*\**\s*(.{10,})$")


def parse_personas(text):
    """Return [{label, description}] from 'Name: description' lines; other lines are skipped."""
    out = []
    for line in text.splitlines():
        # the model sometimes writes "Name: Value Seekers: description"; drop the "Name:" part
        line = re.sub(r"^[\s\-*\d.)#]*\**\s*(persona\s+)?name\s*\**\s*:\s*", "", line.strip(), flags=re.I)
        m = PERSONA_LINE.match(line)
        if m and m.group(1).strip().lower() not in NOT_PERSONA:
            out.append({"label": m.group(1).strip(), "description": m.group(2).strip().strip("*")})
    return out


# words that say little about which customer a persona is; ignored when looking for duplicates
GENERIC_NAME_WORDS = {"customer", "customers", "care", "beauty", "personal", "seeker", "seekers",
                      "enthusiast", "lover", "user", "buyer", "consumer", "advocate", "focused",
                      "oriented", "driven", "conscious", "minded", "the", "and", "of", "a"}


def shared_name_words(labels):
    """Return persona-name pairs that share a key word (e.g. two "Eco-..." personas):
    a sign the final merge left two personas for the same kind of customer."""
    key_words = []
    for label in labels:
        words = set()
        for w in re.findall(r"[a-z]+", label.lower()):
            if w not in GENERIC_NAME_WORDS:
                words.add(w)
        key_words.append(words)
    pairs = []
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            if key_words[i] & key_words[j]:
                pairs.append(f"{labels[i]} / {labels[j]}")
    return pairs


def region_costs(report):
    """Return (regions [{region, wall_s, fresh_tokens, cached_tokens, usd}], totals dict).

    Quail puts one report per AI region in report['regions'] when a query has several."""
    regions = report.get("regions") or [report]
    rows = []
    for i, r in enumerate(regions):
        rows.append({"region": i, "wall_s": r.get("wall_s"), "boot_s": r.get("boot_s"),
                     "fresh_tokens": r.get("fresh_tokens"), "cached_tokens": r.get("cached_tokens"),
                     "usd": r.get("usd_per_query")})
    total = {}
    for key in ("wall_s", "fresh_tokens", "cached_tokens", "usd"):
        values = []
        for r in rows:
            values.append(r[key] or 0)  # a missing value counts as 0
        # sum() rather than a += loop: sum() adds decimals more precisely, and the saved
        # results were made with it
        total[key] = sum(values)
    return rows, total


# ============================================================================================
# 4. METHOD 2: NAME THE K-MEANS CLUSTERS  (--mode name --embed tfidf|minilm)
# Method 1 (kmeans_baseline.py) does the grouping: every customer is in one of k clusters,
# and naming_input.json holds each cluster's top words and example customers. Quail adds the
# meaning: one AI.MAP call per cluster reads them and writes a persona name + description.
# Customers keep their Method 1 cluster; only its label changes, from "Cluster 3" to a name.
#
# The method in short:
#     for each cluster:
#         text = every cluster's top words + this cluster's top words and example customers
#         name, description = AI.MAP(text, name_prompt(k, examples per cluster, dataset name))
#     every customer gets their cluster's name
#
# All clustering and sampling settings (k, examples per cluster, words, top words, embedding,
# seed) come from Method 1's run.json; none are repeated here.
# ============================================================================================
# Prompt v3 (Grace, 2026-12-07). The numbers and the dataset are filled in from the data,
# so the prompt fits any k, number of examples and dataset; for this study (k = 8, 20
# examples) it is v3 word for word. Earlier prompts and their outputs:
# pilots/method2_naming_v1/, v2/. v4 (2026-12-08) dropped the numbers instead ("the other
# groups"), and two clusters per embedding got the same name: pilots/method2_naming_v4/.
NAME_PROMPT_VERSION = "v3"
DATASET_NAME = "Amazon beauty and personal care"  # --dataset-name


def name_prompt(k, n_examples, dataset_name):
    """The namer's instruction, for k clusters with n_examples example customers each."""
    return (f"Above are the most frequent words of all {k} groups of {dataset_name} "
            f"customers, found by clustering their reviews, followed by the most frequent words and "
            f"{n_examples} example customers of one of them, marked \"The group to name\". Name that "
            f"group as a customer persona and describe it in 25 to 40 words: what these customers "
            f"care about, why they buy, and what sets them apart from the other {k - 1} groups. "
            f"Answer in one line: start with a short persona name of 2 to 5 words that describes "
            f"these customers, not a group number, then a colon, then the description. Do not use "
            f"quotation marks. Write nothing else.")


def naming_doc(cluster, all_clusters):
    """The text the namer reads for one cluster: every group's top words (unnumbered), then
    this cluster's top words and its example customers' reviews."""
    parts = [f"Most frequent words in each of the {len(all_clusters)} groups:"]
    for c in all_clusters:
        parts.append("- " + ", ".join(c["top_words"]))
    parts += ["", "The group to name:", ""]
    parts += ["Most frequent words: " + ", ".join(cluster["top_words"]), "", "Customers in this group:"]
    for n, member in enumerate(cluster["members"], 1):
        parts += [f"Customer {n}: {member['text']}", ""]
    return "\n".join(parts)


def parse_name_answer(answer):
    """Split a namer answer "Name: description" at the first colon, after removing quotation
    marks and asterisks. Returns None if there is no colon, name or description."""
    text = answer
    for mark in ('"', "“", "”", "*"):
        text = text.replace(mark, "")
    name, colon, description = text.strip().partition(":")
    if not colon or not name.strip() or not description.strip():
        return None
    return {"label": name.strip(), "description": " ".join(description.split())}


def run_name(customers_csv, model, embed, pilot, dataset_name=DATASET_NAME, from_raw=False):
    """Method 2: name Method 1's clusters with one AI.MAP query and write
    method2_kmeans-quail_bottom-up/<embed>/ with the standard files.

    raw_output.json keeps everything the run used (inputs, prompt, model, SQL, plan, Method 1's
    record). from_raw rebuilds the output files from it without the GPU, so the record always
    shows the prompt and model that produced the answers, not whatever the code says later.
    """
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import run_record  # local only: Modal's container doesn't have this file
    dataset_dir = os.path.join(ROOT, "results", os.path.basename(os.path.dirname(os.path.abspath(customers_csv))))
    m1 = os.path.join(dataset_dir, "method1_kmeans_bottom-up", embed)
    if pilot:
        folder = os.path.join(dataset_dir, "pilots", "method2_kmeans-quail_bottom-up", embed)
    else:
        folder = os.path.join(dataset_dir, "method2_kmeans-quail_bottom-up", embed)
    os.makedirs(folder, exist_ok=True)
    raw_path = os.path.join(folder, "raw_output.json")

    if from_raw:
        run = json.load(open(raw_path, encoding="utf-8"))
        assert "prompt" in run, f"{raw_path} was saved before 2026-12-08 without its prompt; can't reprocess it"
        print(f"reprocessing {raw_path} (prompt {run['prompt_version']}, model {run['model']}, as saved)")
    else:
        m1_run = json.load(open(os.path.join(m1, "run.json"), encoding="utf-8"))
        clusters = json.load(open(os.path.join(m1, "naming_input.json"), encoding="utf-8"))
        # the examples must match the settings Method 1 recorded
        settings = m1_run["settings"]
        assert len(clusters) == settings["k"], "naming_input.json has a different number of clusters than run.json"
        for c in clusters:
            kinds = [m["kind"] for m in c["members"]]
            assert kinds.count("near centre") == settings["near_centre"], f"cluster {c['cluster']}: near-centre count"
            assert kinds.count("random") <= settings["random_members"], f"cluster {c['cluster']}: random count"
            assert len(c["top_words"]) == settings["top_words"], f"cluster {c['cluster']}: top-word count"

        # one row per cluster: the text the namer reads; the prompt's numbers come from Method 1
        rows = []
        for c in clusters:
            rows.append({"id": f"cluster{c['cluster']}", "text": naming_doc(c, clusters)})
        prompt = name_prompt(settings["k"], settings["near_centre"] + settings["random_members"], dataset_name)
        sql = f"""
            SELECT g.id AS cluster, AI.MAP(g.text, {sql_text(prompt)}, 160) AS persona
            FROM clusters g"""
        print(f"name ({NAME_PROMPT_VERSION}): {len(rows)} clusters from {m1}")
        t0 = time.time()
        out, report, plan = run_on_gpu.remote(sql, rows, "clusters", model, "quail")
        sizes = {}
        for c in clusters:
            sizes[str(c["cluster"])] = c["size_dev"]
        run = {"rows": out, "report": report, "round_trip_s": time.time() - t0, "plan": plan,
               "model": model, "prompt_version": NAME_PROMPT_VERSION, "prompt": prompt,
               "dataset_name": dataset_name, "sql": sql, "inputs": rows,
               "size_dev": sizes, "method1_run": m1_run}
        # save the raw GPU output before any processing, so a bug below can't lose a paid run
        with open(raw_path, "w", encoding="utf-8") as f:
            json.dump(run, f, indent=2, ensure_ascii=False)

    # Each result row has two columns: the cluster id, then the answer. Quail may rename
    # columns, so they are read by position, not by name.
    returned = []
    for r in run["rows"]:
        returned.append({"id": list(r.values())[0]})
    reconcile(run["inputs"], returned)

    # parse "Name: description"; an answer that doesn't parse is kept whole and flagged
    named = {}
    for r in run["rows"]:
        cluster_id = list(r.values())[0]
        answer = (list(r.values())[1] or "").strip()
        parsed = parse_name_answer(answer)
        if parsed is None:
            parsed = {"label": f"Unparsed {cluster_id}", "description": answer}
        named[int(cluster_id.replace("cluster", ""))] = parsed

    # checks, on the names exactly as the model wrote them
    labels, words, n_parsed, outside_25_40 = [], [], 0, 0
    for c in sorted(named):
        labels.append(named[c]["label"])
        n_words = len(named[c]["description"].split())
        words.append(n_words)
        if not named[c]["label"].startswith("Unparsed"):
            n_parsed += 1
        if not 25 <= n_words <= 40:
            outside_25_40 += 1
    checks = {"clusters": len(named), "parsed": n_parsed, "labels_distinct": all_distinct(labels),
              "description_words_min": min(words), "description_words_max": max(words),
              "descriptions_outside_25_40_words": outside_25_40,
              "name_pairs_sharing_key_word": shared_name_words(labels)}

    # One final name per cluster, used in every output file. If two clusters got the same
    # name, both get their cluster number added so the groups stay separate.
    for c in sorted(named):
        if labels.count(named[c]["label"]) > 1:
            named[c]["label"] += f" (cluster {c})"

    names_rows, personas = [], []
    for c in sorted(named):
        names_rows.append({"cluster": c, "name": named[c]["label"], "description": named[c]["description"],
                           "size_dev": run["size_dev"][str(c)]})
        personas.append(named[c])
    write_csv(os.path.join(folder, "names.csv"), names_rows, ["cluster", "name", "description", "size_dev"])
    with open(os.path.join(folder, "personas.json"), "w", encoding="utf-8") as f:
        json.dump(personas, f, indent=2, ensure_ascii=False)

    # every customer keeps their Method 1 cluster, now labelled with its name
    persona_of = {}
    with open(os.path.join(m1, "assignments.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            cluster = int(r["persona"].split()[-1])  # Method 1's persona is "Cluster 3"
            persona_of[r["user_id"]] = named[cluster]["label"]
    split_csv = os.path.join(os.path.dirname(customers_csv), "split.csv")
    counts = run_record.write_assignments(folder, persona_of, split_csv)

    m1_run = run["method1_run"]
    run_record.write_run(
        folder, method=2, name=f"k-means + AI naming ({embed})", approach="bottom-up",
        model=f"{m1_run['model']} + {run['model']}", seed=m1_run["seed"],
        settings={"from_method1": m1_run["settings"],  # k, sampling, words, top words (single source)
                  "llm": run["model"], "name_prompt_version": run["prompt_version"],
                  "prompt": run["prompt"], "dataset_name": run["dataset_name"]},
        steps=m1_run["steps"] + [run_record.quail_step("name clusters", run["report"], run["round_trip_s"])],
        customers=counts, extra={"checks": checks, "sql": run["sql"]})
    with open(os.path.join(folder, "plan.txt"), "w", encoding="utf-8") as f:
        f.write(run["plan"])
    print(f"checks: {checks}")
    for c in sorted(named):
        print(f"  cluster {c}: {named[c]['label']}: {named[c]['description']}")
    print(f"wrote {folder}")


# ============================================================================================
# 5. METHODS 3 AND 4: CLASSIFY CUSTOMERS  (--mode classify --method 3|4)
# AI.CLASSIFY puts each customer into one persona. Method 3: LEK's personas
# (src/personas.json). Method 4: the discovered personas (--personas-json). build_sql
# also holds the smoke test and Method 4's discover query, which use the same runner.
#
# The method in short:
#     for each customer:
#         persona = AI.CLASSIFY(history, [the 9 labels], task_description = TASK + all definitions)
# ============================================================================================
TASK = ("Each document is one Amazon customer's beauty and personal care reviews, oldest first. "
        "Choose the shopping persona that best describes this customer across all reviews.")
TASK_WITH_TAGS = TASK.replace("oldest first. ",
                              "oldest first. Each review starts with [date | brand | price | stars]. ")


def build_sql(mode, personas, task=TASK):
    """The SQL for --mode smoke, classify or discover."""
    if mode == "smoke":
        return """
            SELECT r.id AS id, AI.CLASSIFY(r.body, ['praise', 'complaint']) AS kind
            FROM reviews r"""
    if mode == "classify":
        # Quail allows label descriptions of at most 25 words, and the LEK definitions are
        # longer. So the labels go in bare, and every full definition goes in
        # task_description, which has no length limit. Methods 3 and 4 both use this form.
        quoted_labels, definitions = [], []
        for p in personas:
            quoted_labels.append(sql_text(p["label"]))
            definitions.append(f"- {p['label']}: {p['description']}")
        task = task + "\n\nPersonas:\n" + "\n".join(definitions)
        return f"""
            SELECT c.id AS user_id,
                   AI.CLASSIFY(c.history, [{", ".join(quoted_labels)}],
                               {{'task_description': {sql_text(task)}}}) AS persona
            FROM customers c"""
    if mode == "discover":
        return f"""
            SELECT c.id AS user_id, AI.MAP(c.history, {sql_text(DISCOVER_PROMPT)}, 32) AS description
            FROM customers c"""
    raise ValueError(f"unknown mode: {mode}")


def check_method4_personas(personas, path):
    """Refuse a Method 4 personas file unless it is exactly 8 discovered personas followed by
    the fixed "Not enough evidence" label, word for word as in Method 3."""
    assert os.path.normpath(path) != os.path.normpath(LEK_PERSONAS), \
        "--method 4 needs the discovered personas (--personas-json <tree folder>/personas.json), not the LEK list"
    lek_nee = not_enough_entry(LEK_PERSONAS)[0]
    abstain, discovered = [], []
    for p in personas:
        if p["label"].strip().lower() == NOT_ENOUGH.lower():
            abstain.append(p)
        else:
            discovered.append(p)
    assert len(abstain) == 1 and personas[-1] == lek_nee, \
        f"{path}: the last entry must be '{NOT_ENOUGH}', identical to {LEK_PERSONAS}, and appear once"
    assert len(discovered) == 8, f"{path}: needs exactly 8 discovered personas, has {len(discovered)}"
    for p in discovered:
        assert p["description"].strip(), f"{path}: persona {p['label']!r} has no description"


def write_standard_classify(folder, out, report, round_trip_s, personas, personas_json, method,
                            model, split_csv, settings, backend):
    """Write the standard assignments.csv + run.json (src/run_record.py) for a classify run.

    Method 3: one step (classify). Method 4: discover + tree + classify, read from the saved
    reports, so run.json's totals cover the whole method. Every returned persona must be one
    of the offered labels; anything else stops the script (after raw_output.json is saved).
    """
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import run_record  # local only: Modal's container doesn't have this file
    allowed = set()
    for p in personas:
        allowed.add(p["label"])

    # Quail may prefix column names with the table alias ("c.persona"), so try both
    labels = {}
    for r in out:
        user = r.get("user_id", r.get("c.user_id"))
        labels[user] = r.get("persona", r.get("c.persona"))
    outside = set()
    for persona in labels.values():
        if persona not in allowed:
            outside.add(persona)
    assert not outside, f"labels outside the persona list: {sorted(map(str, outside))[:5]}"
    counts = run_record.write_assignments(folder, labels, split_csv)

    persona_counts = {}
    for p in sorted(allowed):
        persona_counts[p] = 0
    for persona in labels.values():
        persona_counts[persona] += 1
    n_nee = persona_counts.get(NOT_ENOUGH, 0)

    steps = []
    if method == 4:  # add the discover and tree steps, so the totals cover the whole method
        m4 = os.path.dirname(os.path.dirname(os.path.abspath(personas_json)))
        disc = json.load(open(os.path.join(m4, "discover_dev", "report.json"), encoding="utf-8"))
        steps.append(run_record.quail_step("discover (dev)", disc, disc.get("modal_round_trip_s"),
                                           customers=disc.get("rows_sent")))
        tree = json.load(open(os.path.join(os.path.dirname(os.path.abspath(personas_json)), "report.json"),
                              encoding="utf-8"))
        steps.append(run_record.quail_step(
            "tree merge + expand (dev)", tree["quail_report"], None,
            query_wall_clock_s=tree["timing"]["query_wall_clock_s"],
            note="ran in one container with 4 sensitivity configurations, so no separate Modal estimate"))
    steps.append(run_record.quail_step(f"classify ({settings['role']})", report, round_trip_s,
                                       backend=backend, customers=len(out)))

    saved_settings = dict(settings)
    saved_settings.pop("sql", None)  # the SQL is long and already in report.json
    saved_settings["personas_file"] = personas_json
    run_record.write_run(
        folder, method=method, name={3: "Quail predefined (LEK personas)", 4: "Quail discovered"}[method],
        approach="top-down" if method == 3 else "bottom-up",
        model=model, seed=2026 if method == 4 else None,
        settings=saved_settings, steps=steps, customers=counts,
        extra={"persona_counts": persona_counts,
               "not_enough_evidence": n_nee, "not_enough_evidence_share": round(n_nee / len(labels), 4)})


# ============================================================================================
# 6. METHOD 4, STEP 1: DISCOVER  (--mode discover --role dev)
# AI.MAP writes one short phrase per dev customer: what they care about and their
# intent when buying. The query itself is built in build_sql (section 5).
#
# The method in short:
#     for each dev customer:
#         phrase = AI.MAP(history, DISCOVER_PROMPT)
# ============================================================================================
# Grace's prompt (2026-12-05), chosen after a test on the same 200 dev customers against an
# older prompt without "intent" (at most 12 words); that test is in pilots/prompt_test_*_dev200/.
DISCOVER_PROMPT = ("Read all of this customer's reviews. In one short phrase (at most 15 words), "
                   "describe what kind of shopper they are: what they care about and their intent "
                   "when buying. "
                   "Do not name specific products or brands.")


# ============================================================================================
# 7. METHOD 4, STEP 2: TREE MERGE  (--mode tree)
# One SQL statement: 7,000 dev phrases -> 16 batches -> 10 personas each -> pairwise
# merges 16 -> 8 -> 4 -> 2 -> 1 -> exactly 8 -> expand step (25-40 word descriptions).
#
# The method in short:
#     lists = [AI.MAP(batch of ~438 phrases, TREE_FIND) for each of 16 batches]   # 10 each
#     while more than one list:
#         lists = [AI.MAP(list 1 + list 2, TREE_MERGE) for each pair of lists]     # 10 each
#         (the last merge uses TREE_FINAL and gives exactly 8)
#     for each of the 8 personas:
#         description = AI.MAP(first-round lists + this persona, TREE_EXPAND)
#     then add "Not enough evidence" -> personas.json, which Method 4's classify step reads
# ============================================================================================
# Prompt version "tree v2" (2026-12-05). The earlier v1 (no expand step) gave 11-20 word
# descriptions; its outputs are in pilots/method4_tree_v1_seeds_0_1_2/.
TREE_BATCHES = 16
_FORMAT = ("Write each line as the persona's name, a colon, and a description of {words} "
           "that says what this customer cares about, why they buy, and how they differ from the "
           "other personas. Do not number the lines. Write nothing else.")
TREE_FIND = ("Each line above describes one Amazon beauty and personal care customer: what they "
             "care about and their intent when buying. Identify exactly 10 distinct customer "
             "personas that together cover these customers. Each persona must describe a different "
             "kind of customer. Do not include a persona for customers whose reviews give too little "
             "information. Write exactly 10 lines, one per persona. "
             + _FORMAT.format(words="20 to 40 words"))
TREE_MERGE = ("Above are two lists of customer personas, List 1 and List 2, each found in a "
              "different random group of Amazon beauty and personal care customers. Merge them into "
              "exactly 10 distinct personas that together cover both lists, giving both lists equal "
              "weight. Combine personas that describe the same kind of customer, and keep a persona "
              "that appears in only one list if it is distinct from the others. Do not include a "
              "persona for customers whose reviews give too little information. Write exactly 10 "
              "lines, one per persona. " + _FORMAT.format(words="20 to 40 words"))
TREE_FINAL = (TREE_MERGE.replace("exactly 10", "exactly 8").replace("20 to 40 words", "25 to 40 words")
              .replace("Write exactly 8 lines",
                       "No two of the 8 personas may describe the same kind of customer: if two "
                       "would overlap, combine them into one. Write exactly 8 lines"))
TREE_EXPAND = ("Above are customer personas found in random groups of Amazon beauty and personal "
               "care customers, and at the end one persona to describe. Using the personas above "
               "as evidence, write a description of 25 to 40 words for that one persona: what this "
               "kind of customer cares about, why they buy, and what sets them apart from other "
               "customers. Write only the description, in one or two sentences, without the "
               "persona's name.")
TRACE_MARK = "### round "  # marks each list in the trace column: "### round 1, list 3"


def build_tree_sql(table, n_batches=TREE_BATCHES):
    """Return the one SQL statement for the tree merge + expand step, and its number of rounds.

    Every CTE is read exactly once, so Quail runs each AI step once. (Reading a round twice,
    e.g. with UNION ALL to return intermediate lists, made Quail recompute the whole chain
    per branch: 15 AI steps instead of 5, checked with explain() on 2026-12-05.)
    Two columns are carried forward through the rounds instead:
      trace     every list so far, each headed "### round <k>, list <g>" (parse_trace splits it)
      evidence  the round-0 lists only: what the expand step reads
    The result has one row per final persona: name, short_description (from the final
    merge), description (from the expand step), and the full trace.
    """
    rounds = n_batches.bit_length() - 1  # 16 batches -> 4 rounds (16 -> 8 -> 4 -> 2 -> 1)
    assert 2 ** rounds == n_batches, "the number of batches must be a power of 2"
    nl = "chr(10)"  # a newline, in SQL
    # round 0: join each batch's phrases into one document, and find 10 personas in it
    ctes = [f"""docs AS (
    SELECT p.batch AS grp, string_agg(p.phrase, {nl} ORDER BY p.id) AS doc
    FROM {table} p GROUP BY p.batch
)""", f"""r0 AS (
    SELECT d.grp AS grp, AI.MAP(d.doc, {sql_text(TREE_FIND)}, 1024) AS list
    FROM docs d
)""", f"""t0 AS (
    SELECT r.grp AS grp, r.list AS list, r.list AS evidence,
           concat('{TRACE_MARK}0, list ', r.grp, {nl}, r.list) AS trace
    FROM r0 r
)"""]
    # rounds 1..: pair up the lists (grp / 2), merge each pair; the last round gives 8
    for k in range(1, rounds + 1):
        prompt = TREE_FINAL if k == rounds else TREE_MERGE
        ctes.append(f"""r{k}_in AS (
    SELECT t.grp / 2 AS grp,
           string_agg(concat('List ', t.grp % 2 + 1, ':', {nl}, t.list), {nl} || {nl} ORDER BY t.grp) AS doc,
           string_agg(t.trace, {nl} || {nl} ORDER BY t.grp) AS trace,
           string_agg(t.evidence, {nl} ORDER BY t.grp) AS evidence
    FROM t{k - 1} t GROUP BY t.grp / 2
)""")
        ctes.append(f"""r{k} AS (
    SELECT i.grp AS grp, i.trace AS trace, i.evidence AS evidence,
           AI.MAP(i.doc, {sql_text(prompt)}, 1024) AS list
    FROM r{k}_in i
)""")
        ctes.append(f"""t{k} AS (
    SELECT r.grp AS grp, r.list AS list, r.evidence AS evidence,
           concat(r.trace, {nl}, {nl}, '{TRACE_MARK}{k}, list ', r.grp, {nl}, r.list) AS trace
    FROM r{k} r
)""")
    # expand step: one row per line of the final list, then one AI.MAP per persona
    ctes.append(f"""lines AS (
    SELECT UNNEST(string_to_array(t.list, {nl})) AS line, t.trace AS trace, t.evidence AS evidence
    FROM t{rounds} t
)""")
    ctes.append(f"""persona_lines AS (
    SELECT trim(regexp_replace(l.line, '^[-*#0-9.) ]+', '')) AS line, l.trace AS trace,
           l.evidence AS evidence
    FROM lines l
    WHERE strpos(l.line, ':') > 0
)""")
    ctes.append(f"""named AS (
    SELECT trim(regexp_replace(split_part(p.line, ':', 1), '[*]', '', 'g')) AS name,
           trim(substr(p.line, strpos(p.line, ':') + 1)) AS short_description,
           concat(p.evidence, {nl}, {nl}, 'Persona to describe: ', p.line) AS doc,
           p.trace AS trace
    FROM persona_lines p
)""")
    ctes.append(f"""expanded AS (
    SELECT n.name AS name, n.short_description AS short_description, n.trace AS trace,
           AI.MAP(n.doc, {sql_text(TREE_EXPAND)}, 160) AS description
    FROM named n
)""")
    return ("WITH\n" + ",\n".join(ctes)
            + "\nSELECT e.name AS name, e.short_description AS short_description,"
              " e.description AS description, e.trace AS trace FROM expanded e"), rounds


def parse_trace(trace):
    """Split the trace column into rows {round, grp, list}, in the order they were written."""
    out = []
    for block in trace.split(TRACE_MARK)[1:]:  # each block: "<k>, list <g>\n<the list>"
        head, _, body = block.partition("\n")
        k, _, g = head.partition(", list ")
        out.append({"round": int(k), "grp": int(g), "list": body.strip()})
    return out


def tree_batches(phrases, n_batches, seed):
    """Shuffle (user_id, phrase) pairs with a seed (IDs sorted first) and deal them into
    n_batches batches of equal size (+-1). Returns rows {id, batch, phrase}."""
    pairs = sorted(phrases)
    random.Random(seed).shuffle(pairs)
    size, extra = divmod(len(pairs), n_batches)  # the first `extra` batches get one more
    rows, start = [], 0
    for b in range(n_batches):
        end = start + size + (1 if b < extra else 0)
        for user_id, phrase in pairs[start:end]:
            rows.append({"id": user_id, "batch": b, "phrase": phrase})
        start = end
    return rows


def prefix_sharing(plan, regions):
    """Return what the measured plan and report say about prefix sharing, per AI step.

    share_prefixes: the planner's choice for each AI step, in plan order.
    cached_tokens / fresh_tokens: per region from Quail's report; cached tokens were read
    from stored attention state (KV) instead of being recomputed.
    """
    flags = re.findall(r"share_prefixes=(\w+)", plan)
    steps_sharing = 0
    for flag in flags:
        if flag == "True":
            steps_sharing += 1
    cached, fresh, per_region = 0, 0, []
    for r in regions:
        cached += r["cached_tokens"] or 0
        fresh += r["fresh_tokens"] or 0
        per_region.append({"region": r["region"], "fresh_tokens": r["fresh_tokens"],
                           "cached_tokens": r["cached_tokens"]})
    cached_share = round(cached / (cached + fresh), 4) if cached + fresh else None
    return {"share_prefixes_per_step": flags, "steps_sharing": steps_sharing,
            "cached_tokens_total": cached, "fresh_tokens_total": fresh,
            "cached_share": cached_share, "per_region": per_region}


def run_tree(customers_csv, model, configs, personas_json, pilot, explain_only, from_raw=False):
    """Method 4, step 2 (tree design): one SQL statement per configuration, all in one container.

    configs: [(batches, seed)]: the official run is (16, 2026); the others are sensitivity
    checks (other seeds: which customers share a batch; 8 / 32 batches: batch size and depth).
    Writes method4_quail_bottom-up/tree_dev_b<B>_seed<S>/ per configuration:
        batches.csv     user_id, batch (which customers went into which batch)
        rounds.csv      round, grp, list, n_parsed: every intermediate and final list
        personas.json   final 8 personas + "Not enough evidence" (Method 3 wording)
        report.json     SQL, prompts, checks, timings (end-to-end, per region), costs
        plan.txt        estimated and measured plans
    and tree_dev_summary.csv: one row per configuration with the checks and timings.
    """
    base = results_folder(customers_csv, "discover", 4, pilot)  # where the output goes
    # input: always the real discover_dev phrases (even for a pilot), dev customers only
    discover_csv = os.path.join(results_folder(customers_csv, "discover", 4, False), "discover_dev", "assignments.csv")
    phrases = []
    with open(discover_csv, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            phrases.append((r["user_id"], r["description"]))
    dev = set(pick_ids(os.path.join(os.path.dirname(customers_csv), "split.csv"), "dev", 0, 0))
    assert set(u for u, _ in phrases) == dev, "discover_dev phrases are not exactly the dev customers"
    not_enough = not_enough_entry(personas_json)

    jobs = []
    for n_batches, seed in configs:
        table = f"phrases_b{n_batches}_seed{seed}"
        sql, rounds = build_tree_sql(table, n_batches)
        jobs.append({"name": f"b{n_batches}_seed{seed}", "batches": n_batches, "seed": seed, "rounds": rounds,
                     "table": table, "sql": sql, "rows": tree_batches(phrases, n_batches, seed)})
    print(f"tree: {len(phrases):,} dev phrases; configurations (batches, seed): {configs}"
          f"{' (explain only)' if explain_only else ''}")

    raw_path = os.path.join(base, "tree_dev_raw_output.json")
    if from_raw:  # reprocess a saved run without the GPU
        raw = json.load(open(raw_path, encoding="utf-8"))
        assert [tuple(c) for c in raw["configs"]] == list(configs), "saved run has other configurations"
        out, round_trip_s = raw["output"], raw["round_trip_s"]
        print(f"reprocessing {raw_path}")
    else:
        t0 = time.time()
        out = run_jobs_on_gpu.remote(jobs, model, explain_only)
        round_trip_s = time.time() - t0
        # save the raw GPU output before any processing, so a bug below can't lose a paid run
        os.makedirs(base, exist_ok=True)
        with open(raw_path, "w", encoding="utf-8") as f:
            json.dump({"configs": configs, "round_trip_s": round_trip_s, "output": out}, f, indent=2)
        print(f"raw output saved to {raw_path}")

    summary = []
    for job in jobs:
        res, rounds, n_batches = out[job["name"]], job["rounds"], job["batches"]
        folder = os.path.join(base, f"tree_dev_{job['name']}" + ("_explain" if explain_only else ""))
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, "plan.txt"), "w", encoding="utf-8") as f:
            f.write("estimated\n" + res["plan_estimated"] + "\n\nmeasured\n" + res.get("plan_measured", "") + "\n")
        if explain_only:
            print(f"{job['name']}: estimated plan in {folder}")
            continue

        batch_rows = []
        for r in job["rows"]:
            batch_rows.append({"user_id": r["id"], "batch": r["batch"]})
        write_csv(os.path.join(folder, "batches.csv"), batch_rows)

        # One row per final persona: name, short_description, description (expand step),
        # trace. Quail may rename output columns (e.g. "e.trace"), so find them by content:
        # the trace column is the one holding "### round".
        rows_out = res["rows"]
        assert rows_out, "the query returned no rows"
        cols = list(rows_out[0])
        trace_col = None
        for col in cols:
            if TRACE_MARK in (rows_out[0][col] or ""):
                trace_col = col
                break
        assert trace_col is not None, "no column holds the trace"
        other_cols = []
        for col in cols:
            if col != trace_col:
                other_cols.append(col)
        name_col, short_col, desc_col = other_cols  # in SELECT order
        for r in rows_out:
            assert r[trace_col] == rows_out[0][trace_col], "rows carry different traces"

        # every list from every round, in order (round, then list number)
        lists = parse_trace(rows_out[0][trace_col])
        lists.sort(key=lambda r: (r["round"], r["grp"]))
        for r in lists:
            r["n_parsed"] = len(parse_personas(r["list"] or ""))
        write_csv(os.path.join(folder, "rounds.csv"), lists, ["round", "grp", "n_parsed", "list"])

        merged, final_rows_csv = [], []
        for r in rows_out:
            merged.append({"label": (r[name_col] or "").strip(), "description": (r[desc_col] or "").strip()})
            final_rows_csv.append({"name": r[name_col], "short_description": r[short_col],
                                   "description": r[desc_col]})
        write_csv(os.path.join(folder, "final_personas.csv"), final_rows_csv,
                  ["name", "short_description", "description"])

        # checks
        labels, words = [], []
        for p in merged:
            labels.append(p["label"])
            words.append(len(p["description"].split()))
        expected, got = {}, {}
        for k in range(rounds + 1):
            expected[k] = n_batches // 2 ** k  # 16, 8, 4, 2, 1 lists
            got[k] = 0
        lists_with_10, final_list = 0, None
        for r in lists:
            got[r["round"]] += 1
            if r["round"] < rounds and r["n_parsed"] == 10:
                lists_with_10 += 1
            if r["round"] == rounds and final_list is None:
                final_list = r["list"]
        outside_25_40 = 0
        for w in words:
            if not 25 <= w <= 40:
                outside_25_40 += 1
        checks = {
            "lists_per_round_expected": expected, "lists_per_round_returned": got,
            "lists_with_10_parsed (rounds before final)": lists_with_10,
            "final_list_parsed": len(parse_personas(final_list)) if final_list is not None else 0,
            "final_personas": len(merged), "exactly_8": len(merged) == 8,
            "labels_distinct": all_distinct(labels),
            "description_words_min": min(words, default=0), "description_words_max": max(words, default=0),
            "descriptions_outside_25_40_words": outside_25_40,
            "name_pairs_sharing_key_word": shared_name_words(labels),
        }

        # timings and costs
        regions, totals = region_costs(res["report"])
        timing = {"query_wall_clock_s": res["query_wall_clock_s"],
                  "ai_wall_s_total": totals["wall_s"], "regions": regions,
                  "inference_usd_total": totals["usd"],
                  "fresh_tokens_total": totals["fresh_tokens"],
                  "container_session_s_all_seeds": out["_session_s"],
                  "modal_round_trip_s_all_seeds": round_trip_s,
                  # prefix sharing: Quail's plan says per AI step whether it shared prompt
                  # prefixes; cached_tokens counts token positions read from KV, not recomputed
                  "prefix_sharing": prefix_sharing(res.get("plan_measured", ""), regions)}

        with open(os.path.join(folder, "personas.json"), "w", encoding="utf-8") as f:
            json.dump(merged + not_enough, f, indent=2, ensure_ascii=False)
        with open(os.path.join(folder, "report.json"), "w", encoding="utf-8") as f:
            json.dump({"model": model, "seed": job["seed"], "batches": n_batches,
                       "rounds": rounds, "customers": len(job["rows"]), "checks": checks,
                       "timing": timing, "prompts": {"find": TREE_FIND, "merge": TREE_MERGE,
                                                     "final": TREE_FINAL},
                       "sql": job["sql"], "quail_report": res["report"]}, f, indent=2)

        # shared name words are flagged for review, not a failure: distinct personas can share terms
        ok = checks["exactly_8"] and checks["labels_distinct"]
        checks["review_flag_shared_name_words"] = bool(checks["name_pairs_sharing_key_word"])
        smallest = len(phrases) // n_batches
        largest = smallest + (1 if len(phrases) % n_batches else 0)
        row = {"config": job["name"], "batches": n_batches, "seed": job["seed"], "rounds": rounds,
               "customers_per_batch": f"{smallest}-{largest}", "ok": ok}
        for key, value in checks.items():
            if not isinstance(value, dict):  # the per-round counts don't fit in one cell
                row[key] = value
        row["query_wall_clock_s"] = round(timing["query_wall_clock_s"], 2)
        row["ai_wall_s_total"] = round(totals["wall_s"], 2)
        row["inference_usd_total"] = round(totals["usd"], 5)
        row["cached_tokens_total"] = timing["prefix_sharing"]["cached_tokens_total"]
        row["steps_sharing_prefixes"] = timing["prefix_sharing"]["steps_sharing"]
        summary.append(row)

        print(f"\n{job['name']}: {'OK' if ok else 'CHECK FAILED'}  {checks}")
        for p in merged:
            print(f"  {p['label']}: {p['description']}")
    if summary:
        write_csv(os.path.join(base, "tree_dev_summary.csv"), summary)
    print(f"\nModal round trip {round_trip_s:.0f} s; container session {out['_session_s']:.0f} s")


# ============================================================================================
# 8. QUAIL VS STOCK VLLM BENCHMARK  (--mode classify ... --repeats R)
# Same SQL on both engines, R times each, alternating order; writes timings.csv.
# ============================================================================================
def benchmark(rows, sql, table, model, repeats, folder, settings):
    """Run the same query on quail and stock_vllm, `repeats` times each, alternating order.

    Order is A B, B A, A B, ... (so repeats=2 gives quail, vllm, vllm, quail): neither
    backend always goes first, when caches are coldest. Every run is saved, with Quail's
    boot_kind (cold/warm), so cold and warm times can be reported apart. Answers are
    compared with the first quail run.
    """
    order = []
    for r in range(repeats):
        if r % 2 == 0:
            order += ["quail", "stock_vllm"]
        else:
            order += ["stock_vllm", "quail"]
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

        answers = {}
        for r in out:
            answers[r["user_id"]] = r.get("persona", r.get("description"))
        if reference is None and backend == "quail":
            reference = answers
        differ = None
        if reference is not None:
            differ = 0
            for user_id, answer in reference.items():
                if answers.get(user_id) != answer:
                    differ += 1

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


# ============================================================================================
# 9. COMMAND-LINE ENTRY POINT
# `modal run src/quail_personas.py --mode ...` starts here and calls the right section.
# ============================================================================================
@app.local_entrypoint()
def main(mode: str = "smoke", customers_csv: str = DEFAULT_CSV, role: str = "dev",
         sample: int = 0, seed: int = 0, model: str = "qwen3-4b-fp8", backend: str = "quail",
         max_words: int = 3000, personas_json: str = "src/personas.json",
         keep_tags: bool = False, repeats: int = 0, method: int = 3, pilot: bool = False,
         tree_configs: str = "16:2026,16:2027,16:2028,8:2026,32:2026",
         explain_only: bool = False, from_raw: bool = False, label_order: str = "original",
         embed: str = "minilm", dataset_name: str = DATASET_NAME):
    # modes with their own section
    if mode == "tree":  # section 7
        configs = []
        for c in tree_configs.split(","):  # "16:2026" -> (16, 2026)
            n_batches, config_seed = c.split(":")
            configs.append((int(n_batches), int(config_seed)))
        run_tree(customers_csv, model, configs, personas_json, pilot, explain_only, from_raw)
        return
    if mode == "name":  # section 4
        run_name(customers_csv, model, embed, pilot, dataset_name, from_raw)
        return

    # smoke, classify (section 5) and discover (section 6): one query over the customers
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
            labels = []
            for p in personas:
                labels.append(p["label"])
            assert all_distinct(labels), "labels must differ by more than case"
            if method == 4:
                check_method4_personas(personas, personas_json)
            # validity check: does the label order change the answers? (default: file order)
            if label_order == "reverse":
                personas = personas[::-1]
            elif label_order.startswith("shuffle-"):
                personas = personas[:]
                random.Random(int(label_order.split("-")[1])).shuffle(personas)
            else:
                assert label_order == "original", "--label-order must be original, reverse or shuffle-<seed>"
            if label_order != "original":
                print("label order:", [p["label"] for p in personas])
    sql = build_sql(mode, personas, TASK_WITH_TAGS if keep_tags else TASK)

    # where the output goes: e.g. method3_quail_top-down/classify_all/
    base = results_folder(customers_csv, mode, method, pilot)
    if mode == "smoke":
        name = "smoke"
    else:
        name = mode + ("_tags" if keep_tags else "") + f"_{role}"
        if sample:
            name += f"_n{sample}"
        if mode == "classify" and label_order != "original":
            name += f"_labels-{label_order}"
    settings = {"mode": mode, "method": 4 if mode == "discover" else method, "pilot": pilot,
                "model": model, "role": role, "sample": sample, "seed": seed,
                "rows_sent": len(rows), "histories_cut": n_cut, "max_words": max_words,
                "keep_tags": keep_tags, "prompt": DISCOVER_PROMPT if mode == "discover" else None,
                "sql": sql, "personas": personas, "label_order": label_order}
    print(f"{mode}: {len(rows):,} customers ({role}), model {model}, "
          f"tags {'kept' if keep_tags else 'removed'}")

    if repeats:  # section 8
        benchmark(rows, sql, table, model, repeats, os.path.join(base, "benchmark" + name[len(mode):]), settings)
        return

    folder = os.path.join(base, name)
    if backend == "stock_vllm":
        folder += "_vllm"
    elif backend != "quail":
        folder += f"_{backend}"
    os.makedirs(folder, exist_ok=True)
    t0 = time.time()
    out, report, plan = run_on_gpu.remote(sql, rows, table, model, backend)
    round_trip_s = time.time() - t0
    # save the raw GPU output before any processing, so a bug below can't lose a paid run
    with open(os.path.join(folder, "raw_output.json"), "w", encoding="utf-8") as f:
        json.dump({"rows": out, "report": report, "round_trip_s": round_trip_s}, f, indent=2)
    missing, dupes = reconcile(rows, out)

    if mode == "classify":
        write_standard_classify(folder, out, report, round_trip_s, personas, personas_json, method,
                                model, split_csv, settings, backend)
    else:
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
