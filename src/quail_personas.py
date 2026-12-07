"""Quail personas: label each customer's review history with Quail AI functions, on Modal.

Quail needs an NVIDIA GPU and Python 3.12, so the SQL runs on a rented H100 on Modal.
This laptop only reads the CSV, sends the rows, and writes the results.

Run from the project folder (persona-study) with .venv active:

    modal run src/quail_personas.py --mode smoke
    modal run src/quail_personas.py --mode classify --role dev --sample 200   # cost check
    modal run src/quail_personas.py --mode discover --role dev                # Method 4, all dev
    modal run src/quail_personas.py --mode group                              # Method 4, step 2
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
    discover  AI.MAP a short free-text persona for each customer (Method 4, step 1).
    group     Method 4, step 2: shuffle the dev phrases (--seed), cut them into batches of
              --batch-size (500), AI.MAP each batch into 8-12 candidate personas, then one
              AI.MAP merges all candidates into 8. Adds "Not enough evidence" with Method 3's
              wording. Writes method4_quail_bottom-up/group_dev/personas.json, which
              step 3 uses: --mode classify --method 4 --personas-json <that file>.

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

# Method 4, step 2 (--mode group): turn the discover phrases into personas.
# Step a: each batch of phrases -> 8 to 12 candidate personas. Step b: all candidates -> 8.
# "Not enough evidence" is not asked for; it is added afterwards with the same wording as
# Method 3 (src/personas.json), so Methods 3 and 4 offer the same abstain option.
GROUP_BATCH = ("Each line above describes one Amazon beauty and personal care shopper. "
               "Group these shoppers into 8 to 12 distinct shopper personas, based on what they "
               "care about and their intent when buying. Write one line per persona, in the form "
               "Name: description. Use a short, plain name and a one-sentence description. "
               "Base the personas only on the lines above. Write nothing else.")
# Merge prompt, by version (--merge-prompt). v1 (2026-12-05) asked for "at most 40 words" and
# got descriptions of at most 11 words, much thinner than Method 3's LEK definitions. v2
# (Grace, 2026-12-05) asks for 25 to 40 words, so both methods give the classifier similar detail.
_MERGE = ("Each line above is a candidate shopper persona, found in a different random batch "
          "of Amazon beauty and personal care shoppers. Many candidates overlap. Merge them "
          "into exactly 8 distinct personas that together cover these shoppers. Write one "
          "line per persona, in the form Name: description. Use a short, plain name and a "
          "description of {length}. Do not include a persona for shoppers whose "
          "reviews give too little information. Write nothing else.")
GROUP_MERGE = {"v1": _MERGE.format(length="at most 40 words"),
               "v2": _MERGE.format(length="25 to 40 words")}

# Method 4, step 2, tree design (--mode tree; Grace, 2026-12-05). One SQL statement: the dev
# phrases go into 16 batches, each batch gives exactly 10 personas, then pairs of lists are
# merged round by round (16 -> 8 -> 4 -> 2 -> 1); the last merge gives exactly 8. Then an
# expand step writes a 25-40 word description for each of the 8, one persona per AI.MAP call,
# with all round-0 lists as evidence. Only Quail's AI.MAP and SQL do the work.
# Prompt version "tree v2" (2026-12-05): v1 (runs with seeds 0/1/2, archived) gave final
# descriptions of 11-20 words and one duplicate persona; v2 adds the expand step and a
# stricter no-overlap rule in the final merge.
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
    rounds = n_batches.bit_length() - 1
    assert 2 ** rounds == n_batches, "the number of batches must be a power of 2"
    nl = "chr(10)"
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
    for block in trace.split(TRACE_MARK)[1:]:
        head, _, body = block.partition("\n")
        k, _, g = head.partition(", list ")
        out.append({"round": int(k), "grp": int(g), "list": body.strip()})
    return out


def tree_batches(phrases, n_batches, seed):
    """Shuffle (user_id, phrase) pairs with a seed (IDs sorted first) and deal them into
    n_batches batches of equal size (+-1). Returns rows {id, batch, phrase}."""
    pairs = sorted(phrases)
    random.Random(seed).shuffle(pairs)
    size, extra = divmod(len(pairs), n_batches)
    rows, start = [], 0
    for b in range(n_batches):
        end = start + size + (b < extra)
        rows += [{"id": u, "batch": b, "phrase": p} for u, p in pairs[start:end]]
        start = end
    return rows


NOT_ENOUGH = "Not enough evidence"
# "Name:" lines that are the model talking, not personas
NOT_PERSONA = {"note", "notes", "summary", "persona", "personas", "name", "description"}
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


def make_batches(phrases, batch_size, seed):
    """Shuffle (user_id, phrase) pairs with a fixed seed and cut them into batches.

    Sorted by user_id first, so the same seed always gives the same batches.
    """
    pairs = sorted(phrases)
    random.Random(seed).shuffle(pairs)
    return [pairs[i:i + batch_size] for i in range(0, len(pairs), batch_size)]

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
LEK_PERSONAS = "src/personas.json"  # Method 3's list; also the source of the fixed 9th label


def check_method4_personas(personas, path):
    """Refuse a Method 4 personas file unless it is exactly 8 discovered personas followed by
    the fixed "Not enough evidence" label, word for word as in Method 3."""
    assert os.path.normpath(path) != os.path.normpath(LEK_PERSONAS), \
        "--method 4 needs the discovered personas (--personas-json <tree folder>/personas.json), not the LEK list"
    lek_nee = [p for p in json.load(open(LEK_PERSONAS, encoding="utf-8")) if p["label"] == NOT_ENOUGH]
    found = [p for p in personas if p["label"].strip().lower() == NOT_ENOUGH.lower()]
    discovered = [p for p in personas if p["label"].strip().lower() != NOT_ENOUGH.lower()]
    assert len(found) == 1 and personas[-1] == lek_nee[0], \
        f"{path}: the last entry must be '{NOT_ENOUGH}', identical to {LEK_PERSONAS}, and appear once"
    assert len(discovered) == 8, f"{path}: needs exactly 8 discovered personas, has {len(discovered)}"
    assert all(p["description"].strip() for p in discovered), f"{path}: a discovered persona has no description"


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
         pilot: bool = False, batch_size: int = 500, merge_prompt: str = "v2",
         merge_only: bool = False, tree_configs: str = "16:2026,16:2027,16:2028,8:2026,32:2026",
         explain_only: bool = False, from_raw: bool = False, label_order: str = "original",
         embed: str = "minilm", name_prompt: str = "v3"):
    if mode == "tree":
        configs = [tuple(int(x) for x in c.split(":")) for c in tree_configs.split(",")]
        run_tree(customers_csv, model, configs, personas_json, pilot, explain_only, from_raw)
        return
    if mode == "name":
        run_name(customers_csv, model, embed, pilot, name_prompt, from_raw)
        return
    if mode == "group":
        run_group(customers_csv, model, batch_size, seed, personas_json, pilot,
                  merge_prompt, merge_only)
        return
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
            if method == 4:
                check_method4_personas(personas, personas_json)
            if label_order != "original":  # validity check: does the label order change answers?
                personas = personas[::-1] if label_order == "reverse" else personas[:]
                if label_order.startswith("shuffle-"):
                    random.Random(int(label_order.split("-")[1])).shuffle(personas)
                assert label_order == "reverse" or label_order.startswith("shuffle-"),                     "--label-order must be original, reverse or shuffle-<seed>"
                print("label order:", [p["label"] for p in personas])
    assert prompt in DISCOVER, f"--prompt must be one of {list(DISCOVER)}"
    sql = build_sql(mode, personas, TASK_WITH_TAGS if keep_tags else TASK, prompt)

    base = results_folder(customers_csv, mode, method, pilot)
    name = "smoke" if mode == "smoke" else (
        mode + ("_old-prompt" if mode == "discover" and prompt == "old" else "")
        + ("_tags" if keep_tags else "") + f"_{role}" + (f"_n{sample}" if sample else "")
        + (f"_labels-{label_order}" if mode == "classify" and label_order != "original" else ""))
    settings = {"mode": mode, "method": 4 if mode == "discover" else method, "pilot": pilot,
                "model": model, "role": role, "sample": sample, "seed": seed,
                "rows_sent": len(rows), "histories_cut": n_cut, "max_words": max_words,
                "keep_tags": keep_tags, "prompt": prompt if mode == "discover" else None,
                "sql": sql, "personas": personas, "label_order": label_order}
    print(f"{mode}: {len(rows):,} customers ({role}), model {model}, "
          f"tags {'kept' if keep_tags else 'removed'}")

    if repeats:
        bench_name = "benchmark" + name[len(mode):].replace("_old-prompt", "")
        benchmark(rows, sql, table, model, repeats, os.path.join(base, bench_name), settings)
        return

    folder = os.path.join(base, name + ("_vllm" if backend == "stock_vllm" else "")
                          + ("" if backend in ("quail", "stock_vllm") else f"_{backend}"))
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


def run_group(customers_csv, model, batch_size, seed, personas_json, pilot,
              merge_prompt="v2", merge_only=False):
    """Method 4, step 2: discover phrases (dev) -> candidate personas per batch -> 8 personas.

    Reads method4_quail_bottom-up/discover_dev/assignments.csv and writes group_dev/:
        batches.csv               step a: batch, customers, candidate lines as the model wrote them
        candidates.csv            step a: every parsed candidate (batch, label, description)
        report_step_a.json        step a: settings, prompt, checks, Quail's report
        merge_output_<v>.txt      step b: the merge answer as written, per merge prompt version
        personas_<v>.json         step b: the 8 merged personas + "Not enough evidence"
        report_merge_<v>.json     step b: prompt, checks, Quail's report
    --merge-only reruns step b from the saved candidates.csv (step a is not repeated).
    Stops with an error (after saving) if the merge does not give exactly 8 distinct personas.
    """
    assert merge_prompt in GROUP_MERGE, f"--merge-prompt must be one of {list(GROUP_MERGE)}"
    base = results_folder(customers_csv, "discover", 4, pilot)  # output; input is always the real discover_dev
    folder = os.path.join(base, "group_dev")
    os.makedirs(folder, exist_ok=True)

    if merge_only:
        with open(os.path.join(folder, "candidates.csv"), encoding="utf-8") as f:
            candidates = list(csv.DictReader(f))
        print(f"group (merge only): {len(candidates)} saved candidates from {folder}")
    else:
        with open(os.path.join(results_folder(customers_csv, "discover", 4, False), "discover_dev", "assignments.csv"), encoding="utf-8") as f:
            phrases = [(r["user_id"], r["description"]) for r in csv.DictReader(f)]
        split_csv = os.path.join(os.path.dirname(customers_csv), "split.csv")
        dev = set(pick_ids(split_csv, "dev", 0, 0))
        assert {u for u, _ in phrases} == dev, "discover_dev phrases are not exactly the dev customers"
        batches = make_batches(phrases, batch_size, seed)
        print(f"group: {len(phrases):,} dev phrases in {len(batches)} batches of up to {batch_size}")

        # step a: candidates per batch, all batches in one query
        rows = [{"id": f"batch{k:02d}", "text": "\n".join(p for _, p in b)} for k, b in enumerate(batches)]
        sql_a = f"""
            SELECT b.id AS batch, AI.MAP(b.text, {sql_text(GROUP_BATCH)}, 1024) AS candidates
            FROM batches b"""
        out_a, report_a, plan_a = run_on_gpu.remote(sql_a, rows, "batches", model, "quail")
        reconcile(rows, [{"id": r["batch"]} for r in out_a])
        out_a.sort(key=lambda r: r["batch"])
        candidates = [dict(batch=r["batch"], **p) for r in out_a for p in parse_personas(r["candidates"] or "")]
        per_batch = {r["batch"]: len(parse_personas(r["candidates"] or "")) for r in out_a}
        print(f"step a: {len(candidates)} candidates; per batch {per_batch}")
        write_csv(os.path.join(folder, "batches.csv"),
                  [{"batch": r["batch"], "customers": len(b), "candidates": r["candidates"]}
                   for r, b in zip(out_a, batches)])
        write_csv(os.path.join(folder, "candidates.csv"), candidates, ["batch", "label", "description"])
        checks_a = {"batches": len(batches), "batches_returned": len(out_a),
                    "batches_with_8_to_12": sum(8 <= n <= 12 for n in per_batch.values()),
                    "candidates": len(candidates)}
        with open(os.path.join(folder, "report_step_a.json"), "w", encoding="utf-8") as f:
            json.dump({"model": model, "batch_size": batch_size, "seed": seed, "checks": checks_a,
                       "prompt_batch": GROUP_BATCH, "sql_batch": sql_a, "report_batch": report_a,
                       "plan": plan_a}, f, indent=2)

    # step b: merge all candidates into 8
    merge_doc = "\n".join(f"{c['label']}: {c['description']}" for c in candidates)
    sql_b = f"""
            SELECT m.id AS id, AI.MAP(m.text, {sql_text(GROUP_MERGE[merge_prompt])}, 1024) AS personas
            FROM merge m"""
    out_b, report_b, plan_b = run_on_gpu.remote(sql_b, [{"id": "merge", "text": merge_doc}],
                                                "merge", model, "quail")
    merge_text = out_b[0]["personas"] or ""
    merged = parse_personas(merge_text)

    # checks, then save everything before deciding whether it passed
    labels = [p["label"] for p in merged]
    words = [len(p["description"].split()) for p in merged]
    checks = {"candidates": len(candidates), "merged_personas": len(merged),
              "labels_unique": len({l.lower() for l in labels}) == len(labels),
              "description_words_min": min(words, default=0),
              "description_words_max": max(words, default=0)}
    not_enough = [p for p in json.load(open(personas_json, encoding="utf-8")) if p["label"] == NOT_ENOUGH]
    assert len(not_enough) == 1, f"{personas_json} has no '{NOT_ENOUGH}' label to copy"
    with open(os.path.join(folder, f"merge_output_{merge_prompt}.txt"), "w", encoding="utf-8") as f:
        f.write(merge_text)
    with open(os.path.join(folder, f"personas_{merge_prompt}.json"), "w", encoding="utf-8") as f:
        json.dump(merged + not_enough, f, indent=2, ensure_ascii=False)
    with open(os.path.join(folder, f"report_merge_{merge_prompt}.json"), "w", encoding="utf-8") as f:
        json.dump({"model": model, "merge_prompt": merge_prompt, "checks": checks,
                   "prompt_merge": GROUP_MERGE[merge_prompt], "sql_merge": sql_b,
                   "report_merge": report_b, "plan": plan_b}, f, indent=2)

    print(merge_text)
    print(f"checks: {checks}")
    print(f"wrote {folder} (merge prompt {merge_prompt})")
    assert len(merged) == 8 and checks["labels_unique"], \
        "merge did not give 8 distinct personas: read the merge output before using the personas file"


@app.function(image=image, gpu="H100!", timeout=3 * 3600, memory=65_536,
              volumes={"/root/.cache/huggingface": hf_cache, "/root/.cache/kernels": kernel_cache})
def run_jobs_on_gpu(jobs, model, explain_only=False):
    """Run several queries in one container (one model load). jobs: [{name, table, sql, rows}].

    Returns per job: rows, Quail's report, estimated and measured plans, and the wall-clock
    time of query.run() measured inside the container (so it excludes container start).
    With explain_only, returns only the estimated plans (the model answers nothing).
    """
    import pyarrow as pa
    import quail

    t_boot = time.time()
    out = {}
    config = quail.EngineConfig(model=model, device="h100-sxm")
    with quail.Session(config=config) as session:
        for job in jobs:
            rows = job["rows"]
            data = pa.table({k: [r[k] for r in rows] for k in rows[0]})
            session.register(job["table"], quail.DocumentProvider.from_table(data, id_col="id"))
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


def region_costs(report):
    """Return (regions [{region, wall_s, fresh_tokens, cached_tokens, usd}], totals dict).

    Quail puts one report per AI region in report['regions'] when a query has several."""
    regions = report.get("regions") or [report]
    rows = [{"region": i, "wall_s": r.get("wall_s"), "boot_s": r.get("boot_s"),
             "fresh_tokens": r.get("fresh_tokens"), "cached_tokens": r.get("cached_tokens"),
             "usd": r.get("usd_per_query")} for i, r in enumerate(regions)]
    total = {k: sum(r[k] or 0 for r in rows) for k in ("wall_s", "fresh_tokens", "cached_tokens", "usd")}
    return rows, total


# words that say little about which customer a persona is; ignored when looking for duplicates
GENERIC_NAME_WORDS = {"customer", "customers", "care", "beauty", "personal", "seeker", "seekers",
                      "enthusiast", "lover", "user", "buyer", "consumer", "advocate", "focused",
                      "oriented", "driven", "conscious", "minded", "the", "and", "of", "a"}


def shared_name_words(labels):
    """Return persona-name pairs that share a key word (e.g. two "Eco-..." personas):
    a sign the final merge left two personas for the same kind of customer."""
    keys = [{w for w in re.findall(r"[a-z]+", l.lower()) if w not in GENERIC_NAME_WORDS} for l in labels]
    return [f"{labels[i]} / {labels[j]}" for i in range(len(labels)) for j in range(i + 1, len(labels))
            if keys[i] & keys[j]]


def prefix_sharing(plan, regions):
    """Return what the measured plan and report say about prefix sharing, per AI step.

    share_prefixes: the planner's choice for each AI step, in plan order.
    cached_tokens / fresh_tokens: per region from Quail's report; cached tokens were read
    from stored attention state (KV) instead of being recomputed.
    """
    flags = re.findall(r"share_prefixes=(\w+)", plan)
    cached = sum(r["cached_tokens"] or 0 for r in regions)
    fresh = sum(r["fresh_tokens"] or 0 for r in regions)
    return {"share_prefixes_per_step": flags,
            "steps_sharing": sum(f == "True" for f in flags),
            "cached_tokens_total": cached, "fresh_tokens_total": fresh,
            "cached_share": round(cached / (cached + fresh), 4) if cached + fresh else None,
            "per_region": [{"region": r["region"], "fresh_tokens": r["fresh_tokens"],
                            "cached_tokens": r["cached_tokens"]} for r in regions]}


def word_overlap(a, b):
    """Share of distinct content words two descriptions have in common (Jaccard, 0 to 1)."""
    stop = {"a", "an", "and", "the", "of", "to", "for", "in", "on", "with", "who", "their", "they",
            "that", "this", "is", "are", "by", "from", "as", "at", "or", "but", "than", "over",
            "customer", "customers", "shopper", "shoppers", "products", "product"}
    wa = {w for w in re.findall(r"[a-z]+", a.lower()) if w not in stop}
    wb = {w for w in re.findall(r"[a-z]+", b.lower()) if w not in stop}
    return len(wa & wb) / len(wa | wb) if wa | wb else 0.0


def run_tree(customers_csv, model, configs, personas_json, pilot, explain_only, from_raw=False):
    """Method 4, step 2 (tree design): one SQL statement per configuration, all in one container.

    configs: [(batches, seed)], e.g. 16 batches with seeds 0, 1, 2 (sensitivity to which customers
    share a batch) and 8 / 32 batches with seed 0 (sensitivity to batch size and tree depth).
    Writes method4_quail_bottom-up/tree_dev_b<B>_seed<S>/ per configuration:
        batches.csv     user_id, batch (which customers went into which batch)
        rounds.csv      round, grp, list, n_parsed: every intermediate and final list
        personas.json   final 8 personas + "Not enough evidence" (Method 3 wording)
        report.json     SQL, prompts, checks, timings (end-to-end, per region), costs
        plan.txt        estimated and measured plans
    and tree_dev_summary.csv: one row per configuration with the checks and timings.
    """
    base = results_folder(customers_csv, "discover", 4, pilot)  # output; input is always the real discover_dev
    with open(os.path.join(results_folder(customers_csv, "discover", 4, False), "discover_dev", "assignments.csv"), encoding="utf-8") as f:
        phrases = [(r["user_id"], r["description"]) for r in csv.DictReader(f)]
    dev = set(pick_ids(os.path.join(os.path.dirname(customers_csv), "split.csv"), "dev", 0, 0))
    assert {u for u, _ in phrases} == dev, "discover_dev phrases are not exactly the dev customers"
    not_enough = [p for p in json.load(open(personas_json, encoding="utf-8")) if p["label"] == NOT_ENOUGH]
    assert len(not_enough) == 1, f"{personas_json} has no '{NOT_ENOUGH}' label to copy"

    jobs = []
    for b, s in configs:
        table = f"phrases_b{b}_seed{s}"
        sql, rounds = build_tree_sql(table, b)
        jobs.append({"name": f"b{b}_seed{s}", "batches": b, "seed": s, "rounds": rounds,
                     "table": table, "sql": sql, "rows": tree_batches(phrases, b, s)})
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
        write_csv(os.path.join(folder, "batches.csv"),
                  [{"user_id": r["id"], "batch": r["batch"]} for r in job["rows"]])
        # One row per final persona: name, short_description, description (expand step),
        # trace. Quail may rename output columns (e.g. "e.trace"), so find them by content.
        rows_out = res["rows"]
        assert rows_out, "the query returned no rows"
        cols = list(rows_out[0])
        trace_col = next(k for k in cols if TRACE_MARK in (rows_out[0][k] or ""))
        name_col, short_col, desc_col = [k for k in cols if k != trace_col]  # SELECT order
        lists = sorted(parse_trace(rows_out[0][trace_col]), key=lambda r: (r["round"], r["grp"]))
        assert all(r[trace_col] == rows_out[0][trace_col] for r in rows_out), "rows carry different traces"
        for r in lists:
            r["n_parsed"] = len(parse_personas(r["list"] or ""))
        write_csv(os.path.join(folder, "rounds.csv"), lists, ["round", "grp", "n_parsed", "list"])

        merged = [{"label": (r[name_col] or "").strip(), "description": (r[desc_col] or "").strip()}
                  for r in rows_out]
        write_csv(os.path.join(folder, "final_personas.csv"),
                  [{"name": r[name_col], "short_description": r[short_col],
                    "description": r[desc_col]} for r in rows_out],
                  ["name", "short_description", "description"])
        labels = [p["label"] for p in merged]
        words = [len(p["description"].split()) for p in merged]
        final_rows = [r for r in lists if r["round"] == rounds]
        expected = {k: n_batches // 2 ** k for k in range(rounds + 1)}
        got = {k: sum(r["round"] == k for r in lists) for k in range(rounds + 1)}
        checks = {
            "lists_per_round_expected": expected, "lists_per_round_returned": got,
            "lists_with_10_parsed (rounds before final)":
                sum(r["n_parsed"] == 10 for r in lists if r["round"] < rounds),
            "final_list_parsed": len(parse_personas(final_rows[0]["list"])) if final_rows else 0,
            "final_personas": len(merged), "exactly_8": len(merged) == 8,
            "labels_distinct": len({l.lower() for l in labels}) == len(labels),
            "description_words_min": min(words, default=0), "description_words_max": max(words, default=0),
            "descriptions_outside_25_40_words": sum(not 25 <= w <= 40 for w in words),
            "name_pairs_sharing_key_word": shared_name_words(labels),
        }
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
        summary.append({"config": job["name"], "batches": n_batches, "seed": job["seed"],
                        "rounds": rounds, "customers_per_batch": f"{len(phrases) // n_batches}-{-(-len(phrases) // n_batches)}",
                        "ok": ok, **{k: v for k, v in checks.items()
                        if not isinstance(v, dict)}, "query_wall_clock_s": round(timing["query_wall_clock_s"], 2),
                        "ai_wall_s_total": round(totals["wall_s"], 2),
                        "inference_usd_total": round(totals["usd"], 5),
                        "cached_tokens_total": timing["prefix_sharing"]["cached_tokens_total"],
                        "steps_sharing_prefixes": timing["prefix_sharing"]["steps_sharing"]})
        print(f"\n{job['name']}: {'OK' if ok else 'CHECK FAILED'}  {checks}")
        for p in merged:
            print(f"  {p['label']}: {p['description']}")
    if summary:
        write_csv(os.path.join(base, "tree_dev_summary.csv"), summary)
    print(f"\nModal round trip {round_trip_s:.0f} s; container session {out['_session_s']:.0f} s")


def write_standard_classify(folder, out, report, round_trip_s, personas, personas_json, method,
                            model, split_csv, settings, backend):
    """Write the standard assignments.csv + run.json (src/run_record.py) for a classify run.

    Method 3: one step (classify). Method 4: discover + tree + classify, read from the saved
    reports, so run.json's totals cover the whole method. Every returned persona must be one
    of the offered labels; anything else stops the script (after raw_output.json is saved).
    """
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import run_record  # local only: Modal's container doesn't have this file
    allowed = {p["label"] for p in personas}
    labels = {}
    for r in out:
        user = r.get("user_id", r.get("c.user_id"))
        persona = r.get("persona", r.get("c.persona"))
        labels[user] = persona
    bad = {p for p in labels.values() if p not in allowed}
    assert not bad, f"labels outside the persona list: {sorted(map(str, bad))[:5]}"
    counts = run_record.write_assignments(folder, labels, split_csv)
    n_nee = sum(p == NOT_ENOUGH for p in labels.values())

    steps = []
    if method == 4:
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
    name = {3: "Quail predefined (LEK personas)", 4: "Quail discovered"}[method]
    run_record.write_run(
        folder, method=method, name=name, approach="top-down" if method == 3 else "bottom-up",
        model=model, seed=2026 if method == 4 else None,
        settings={k: v for k, v in settings.items() if k not in ("sql",)} | {"personas_file": personas_json},
        steps=steps, customers=counts,
        extra={"persona_counts": {p: sum(v == p for v in labels.values()) for p in sorted(allowed)},
               "not_enough_evidence": n_nee, "not_enough_evidence_share": round(n_nee / len(labels), 4)})


# Method 2 (--mode name): name each k-means cluster as a customer persona with AI.MAP.
# Same answer format and description length as Method 4's final personas, so the two
# methods' personas can be compared and used the same way. 8 independent calls, one per
# cluster (the namer does not see the other clusters).
NAME_CLUSTER = {
    # v1 (2026-12-05): each cluster named on its own. Gave generic, repeated names (MiniLM: 4 of
    # 8 "...Value-Driven / Budget-Conscious Beauty Enthusiasts"), so it was revised once (the one
    # revision agreed for Method 2). Results kept in pilots/method2_naming_v1/.
    "v1": ("Above are the most frequent words and 20 example customers from one group of Amazon "
           "beauty and personal care customers, found by clustering their reviews. Name this group "
           "as a customer persona and describe it in 25 to 40 words: what these customers care "
           "about and why they buy. Answer in one line, as the persona's name, a colon, and the "
           "description. Write nothing else."),
    # v2 (Grace, 2026-12-05): the namer also sees every group's top words and is asked what sets
    # this group apart, like the distinctness rule in Method 4's final merge.
    "v2": ("Above are the most frequent words of all 8 groups of Amazon beauty and personal care "
           "customers, found by clustering their reviews, followed by 20 example customers from one "
           "of them. Name that group as a customer persona and describe it in 25 to 40 words: what "
           "these customers care about, why they buy, and what sets them apart from the other 7 "
           "groups. Answer in one line, as the persona's name, a colon, and the description. Do not "
           "use quotation marks. Write nothing else."),
    # v3 (Grace, 2026-12-07): format-only fix to v2. v2's input numbered the groups ("the group
    # to name is group 7"), so 4 of 8 names per version came back as "Group 3 Persona" etc.
    # v3 lists the other groups without numbers, marks the target "The group to name", and asks
    # for a 2-5 word persona name. Same content instruction as v2; v2 + v3 = Method 2's one revision.
    "v3": ("Above are the most frequent words of all 8 groups of Amazon beauty and personal care "
           "customers, found by clustering their reviews, followed by the most frequent words and 20 "
           "example customers of one of them, marked \"The group to name\". Name that group as a customer persona and "
           "describe it in 25 to 40 words: what these customers care about, why they buy, and what "
           "sets them apart from the other 7 groups. Answer in one line: start with a short persona "
           "name of 2 to 5 words that describes these customers, not a group number, then a colon, "
           "then the description. Do not use quotation marks. Write nothing else."),
}
EMBED_DIRS = {"tfidf": "tfidf", "minilm": "minilm"}
NAME_PROMPT_OFFICIAL = "v3"  # the version whose results are Method 2; others go to pilots/


def naming_doc(cluster, all_clusters=None, numbered=True):
    """The text the namer reads for one cluster: (v2, v3) every group's top words, then this
    cluster's top words and its 20 members' reviews. v2 numbers the groups; v3 doesn't."""
    parts = []
    if all_clusters and numbered:
        parts += ["Most frequent words in each of the 8 groups:"]
        parts += [f"Group {c['cluster']}: " + ", ".join(c["top_words"]) for c in all_clusters]
        parts += ["", f"The group to name is group {cluster['cluster']}.", ""]
    elif all_clusters:
        parts += ["Most frequent words in each of the 8 groups:"]
        parts += ["- " + ", ".join(c["top_words"]) for c in all_clusters]
        parts += ["", "The group to name:", ""]
    parts += ["Most frequent words: " + ", ".join(cluster["top_words"]), "", "Customers in this group:"]
    for n, m in enumerate(cluster["members"], 1):
        parts += [f"Customer {n}: {m['text']}", ""]
    return "\n".join(parts)


def parse_name_answer(answer):
    """Parse a namer answer into {label, description}: strips quotation marks, and accepts a
    dash (" - " or " – ") when there is no colon. None if it can't be parsed."""
    text = answer.strip().replace("“", '"').replace("”", '"')
    parsed = parse_personas(text.replace('"', ""))
    if parsed:
        return parsed[0]
    m = re.match(r"^\s*(.{2,80}?)\s+[–—-]\s+(.{10,})$", text.replace('"', ""), re.S)
    return {"label": m.group(1).strip(), "description": m.group(2).strip()} if m else None


def run_name(customers_csv, model, embed, pilot, name_prompt="v3", from_raw=False):
    """Method 2: read Method 1's naming_input.json, name the 8 clusters with one AI.MAP query,
    and write method2_kmeans-quail_bottom-up/<embed>/ with the standard files.
    Superseded prompt versions (v1, v2) write to pilots/method2_naming_<v>/<embed>/ instead.
    from_raw reprocesses that folder's saved raw_output.json without the GPU."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import run_record
    dataset_dir = os.path.join(ROOT, "results", os.path.basename(os.path.dirname(os.path.abspath(customers_csv))))
    m1 = os.path.join(dataset_dir, "method1_kmeans_bottom-up", EMBED_DIRS[embed])
    clusters = json.load(open(os.path.join(m1, "naming_input.json"), encoding="utf-8"))
    assert name_prompt in NAME_CLUSTER, f"--name-prompt must be one of {list(NAME_CLUSTER)}"
    if name_prompt != NAME_PROMPT_OFFICIAL:  # superseded versions are kept as pilots
        folder = os.path.join(dataset_dir, "pilots", f"method2_naming_{name_prompt}", EMBED_DIRS[embed])
    else:
        folder = os.path.join(dataset_dir, *(["pilots"] if pilot else []), "method2_kmeans-quail_bottom-up",
                              EMBED_DIRS[embed])
    os.makedirs(folder, exist_ok=True)

    rows = [{"id": f"cluster{c['cluster']}",
             "text": naming_doc(c, clusters if name_prompt in ("v2", "v3") else None,
                                numbered=name_prompt == "v2")} for c in clusters]
    sql = f"""
            SELECT g.id AS cluster, AI.MAP(g.text, {sql_text(NAME_CLUSTER[name_prompt])}, 160) AS persona
            FROM clusters g"""
    print(f"name ({name_prompt}): {len(rows)} clusters from {m1}")
    raw_path = os.path.join(folder, "raw_output.json")
    if from_raw:
        raw = json.load(open(raw_path, encoding="utf-8"))
        out, report, round_trip_s = raw["rows"], raw["report"], raw["round_trip_s"]
        plan = open(os.path.join(folder, "plan.txt"), encoding="utf-8").read()
    else:
        t0 = time.time()
        out, report, plan = run_on_gpu.remote(sql, rows, "clusters", model, "quail")
        round_trip_s = time.time() - t0
        with open(raw_path, "w", encoding="utf-8") as f:
            json.dump({"rows": out, "report": report, "round_trip_s": round_trip_s}, f, indent=2)
    reconcile(rows, [{"id": next(iter(r.values()))} for r in out])

    # parse "Name: description"; a cluster whose answer doesn't parse keeps its raw answer
    named = {}
    for r in out:
        cid, answer = list(r.values())[0], (list(r.values())[1] or "").strip()
        parsed = parse_name_answer(answer)
        named[int(cid.replace("cluster", ""))] = parsed or {"label": f"Unparsed {cid}", "description": answer}
    labels = [named[c]["label"] for c in sorted(named)]
    words = [len(named[c]["description"].split()) for c in sorted(named)]
    checks = {"clusters": len(clusters), "named": len(named),
              "parsed": sum(not n["label"].startswith("Unparsed") for n in named.values()),
              "labels_distinct": len({l.lower() for l in labels}) == len(labels),
              "description_words_min": min(words), "description_words_max": max(words),
              "name_pairs_sharing_key_word": shared_name_words(labels)}
    write_csv(os.path.join(folder, "names.csv"),
              [{"cluster": c, "name": named[c]["label"], "description": named[c]["description"],
                "size_dev": next(x["size_dev"] for x in clusters if x["cluster"] == c)} for c in sorted(named)],
              ["cluster", "name", "description", "size_dev"])
    with open(os.path.join(folder, "personas.json"), "w", encoding="utf-8") as f:
        json.dump([named[c] for c in sorted(named)], f, indent=2, ensure_ascii=False)

    # standard files: every customer keeps its k-means cluster, now with the cluster's name.
    # If two clusters got the same name, the cluster number is added so groups stay separate.
    dup = {l for l in labels if labels.count(l) > 1}
    name_of = {c: named[c]["label"] + (f" (cluster {c})" if named[c]["label"] in dup else "") for c in named}
    with open(os.path.join(m1, "assignments.csv"), encoding="utf-8") as f:
        m1_rows = list(csv.DictReader(f))
    split_csv = os.path.join(os.path.dirname(customers_csv), "split.csv")
    counts = run_record.write_assignments(
        folder, {r["user_id"]: name_of[int(r["persona"].split()[-1])] for r in m1_rows}, split_csv)
    m1_run = json.load(open(os.path.join(m1, "run.json"), encoding="utf-8"))
    run_record.write_run(
        folder, method=2, name=f"k-means + AI naming ({EMBED_DIRS[embed]})", approach="bottom-up",
        model=f"{m1_run['model']} + {model}", seed=m1_run["seed"],
        settings={"k": m1_run["settings"]["k"], "embed": embed, "members_per_cluster": "10 near centre + 10 random (dev)",
                  "words_per_member": 300, "top_words": 15, "name_prompt": name_prompt,
                  "prompt": NAME_CLUSTER[name_prompt]},
        steps=m1_run["steps"] + [run_record.quail_step("name clusters", report, round_trip_s)],
        customers=counts, extra={"checks": checks, "sql": sql})
    with open(os.path.join(folder, "plan.txt"), "w", encoding="utf-8") as f:
        f.write(plan)
    print(f"checks: {checks}")
    for c in sorted(named):
        print(f"  cluster {c}: {named[c]['label']}: {named[c]['description']}")
    print(f"wrote {folder}")
