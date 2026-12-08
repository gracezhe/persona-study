"""Classic baseline (Method 1): group customers with k-means over their review histories.

Customers and their roles come from split.csv (next to the customers csv). Everything
that learns from the data is fit on the **dev** customers only, then applied to test:

    TF-IDF vocabulary and IDF   fit on dev, transform dev + test
    SVD (100 dimensions)        fit on dev, transform dev + test   (--embed tfidf)
    MiniLM embeddings           pretrained, nothing fitted          (--embed st)
    k-means centres             fit on dev, test customers get the nearest centre (predict)

So test customers never shape the clusters, and the clusters can be scored on test later.

Writes to results/<dataset>/method1_kmeans_bottom-up/<tfidf|minilm>/ (plus _seed<N> when
--seed is not the study seed, 2026):

    assignments.csv   user_id, role, persona ("Cluster 0".. "Cluster 7"), all customers
    run.json          settings, seed, time per step (laptop, $0), see src/run_record.py
    clusters.md       per cluster: dev and test sizes, top words, 3 dev customers near the centre
    scores.csv        silhouette score on dev for each k tried

Run from the project folder (persona-study):

    py src/kmeans_baseline.py data/processed/beauty_and_personal_care/sample_customers.csv
    py src/kmeans_baseline.py data/processed/beauty_and_personal_care/sample_customers.csv --embed st

--k is 8 by default (Grace's choice, to match 8 personas). --k 4-10 tries a range and keeps
the best silhouette on dev, for exploration only.
--embed tfidf (default) needs scikit-learn only. --embed st uses the all-MiniLM-L6-v2
sentence embedding model (sentence-transformers); it reads only the first 256 word pieces
of each history.
The [date | brand | $price | stars] tags are removed before embedding, as for every method.

The functions can also be imported from a notebook: `from kmeans_baseline import embed`.

Map of this file (search for the "=====" headings):

    1. Shared settings and loading       customers + roles from split.csv, tags removed
    2. Method 1: k-means                 embed, fit_kmeans, describe_clusters
    3. Method 2's input                  naming_input: 20 example customers per cluster
                                         (the naming itself runs on Quail: quail_personas.py
                                         --mode name)
    4. Command-line entry point (main)   runs 2 and 3 and writes the files

Why Method 1 is in its own file: it runs on the laptop with scikit-learn, while the Quail
methods run on a Modal GPU container that doesn't have scikit-learn.
"""
import argparse
import csv
import json
import os
import re
import sys
import time

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize

import run_record  # src/run_record.py: the standard assignments.csv + run.json

# ============================================================================================
# 1. SHARED SETTINGS AND LOADING
# ============================================================================================
csv.field_size_limit(min(sys.maxsize, 2**31 - 1))
TAG =re.compile(r"^\[[^\]]*\]\s*", re.M)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EMBED_FOLDERS = {"tfidf": "tfidf", "st": "minilm"}  # --embed value -> results subfolder
STUDY_SEED = 2026  # Grace, 2026-12-05: seed 2026 for every method setting
# How each cluster is described, for clusters.md and for Method 2's namer (naming_input).
# Written into run.json, so Method 2 reads them from there instead of repeating them.
# Chosen settings, not derived (wiki: design-evidence, Method 2).
TOP_WORDS = 15        # most frequent words per cluster
NEAR_CENTRE = 10      # example customers nearest the cluster centre
RANDOM_MEMBERS = 10   # plus example customers drawn at random from the rest (seeded)
MAX_WORDS = 300       # each example customer's history is cut to its first MAX_WORDS words


def strip_tags(history):
    """Remove the [date | brand | $price | stars] line tags from a history cell."""
    return TAG.sub("", history)


def load_customers(path, split_csv):
    """Return (user_ids, texts, roles) for the customers in split.csv, tags removed.

    Checks that split.csv and the customers csv hold exactly the same customers.
    """
    roles = {r["user_id"]: r["role"] for r in csv.DictReader(open(split_csv, encoding="utf-8"))}
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    ids = [r["user_id"] for r in rows]
    assert len(ids) == len(set(ids)), "duplicate user_id in customers csv"
    assert set(ids) == set(roles), (f"customers csv and split.csv differ: "
                                    f"{len(set(ids) - set(roles))} not in split, "
                                    f"{len(set(roles) - set(ids))} not in customers")
    return ids, [strip_tags(r["history"]) for r in rows], np.array([roles[u] for u in ids])


# ============================================================================================
# 2. METHOD 1: K-MEANS
# Turn each history into a vector (TF-IDF + SVD, or MiniLM), fit k-means on dev, describe
# each cluster by its top words and the customers nearest its centre.
# ============================================================================================
def embed(texts, dev, method="tfidf", seed=0):
    """Return (X, tfidf, words) for all customers, fitting only on the dev rows.

    X: unit-length vectors. tfidf: the TF-IDF fitted on dev. words: its matrix for all
    customers (describe_clusters uses it for top words).
    """
    tfidf = TfidfVectorizer(stop_words="english", min_df=3, max_df=0.5, sublinear_tf=True)
    tfidf.fit([t for t, d in zip(texts, dev) if d])
    words = tfidf.transform(texts)
    if method == "tfidf":
        svd = TruncatedSVD(n_components=100, random_state=seed).fit(words[dev])
        X = svd.transform(words)
    elif method == "st":
        from sentence_transformers import SentenceTransformer
        X = SentenceTransformer("all-MiniLM-L6-v2").encode(texts, batch_size=32, show_progress_bar=True)
    else:
        raise ValueError(f"unknown embed method: {method}")
    return normalize(X), tfidf, words


def fit_kmeans(X_dev, ks, seed=0):
    """Fit k-means on dev for each k. Return (best_k, fitted model, {k: dev silhouette})."""
    scores, models = {}, {}
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X_dev)
        scores[k] = silhouette_score(X_dev, km.labels_)
        models[k] = km
        print(f"  k={k}: silhouette on dev {scores[k]:.3f}")
    best = max(scores, key=scores.get)
    return best, models[best], scores


def describe_clusters(labels, X, words, tfidf, ids, texts, n_words=TOP_WORDS, n_examples=3):
    """Per cluster: size, top words, examples nearest the centre. Pass dev rows only."""
    vocab = np.array(tfidf.get_feature_names_out())
    out = []
    for c in sorted(set(labels.tolist())):
        members = np.where(labels == c)[0]
        top = vocab[np.asarray(words[members].mean(axis=0)).ravel().argsort()[::-1][:n_words]]
        centre = X[members].mean(axis=0)
        near = members[np.argsort(-(X[members] @ centre))[:n_examples]]
        out.append({"cluster": c, "size": len(members), "top_words": list(top),
                    "examples": [(ids[i], " ".join(texts[i].split())[:400]) for i in near]})
    return out


# ============================================================================================
# 3. METHOD 2'S INPUT
# What the Quail namer reads for each cluster. The naming step itself is in
# quail_personas.py, section 4 (--mode name).
# ============================================================================================
def naming_input(labels, X, words, tfidf, ids, texts, seed, n_words=TOP_WORDS, n_near=NEAR_CENTRE,
                 n_random=RANDOM_MEMBERS, max_words=MAX_WORDS):
    """Method 2's input: per cluster, its top words and example customers. Pass dev rows only.

    Members: the n_near customers nearest the cluster centre plus n_random others drawn at
    random (seeded), so the namer also sees customers far from the centre. Each history is
    cut to its first max_words words. Defaults: the constants at the top of this file
    (idea from BERTopic and Clio).
    """
    vocab = np.array(tfidf.get_feature_names_out())
    rng = np.random.default_rng(seed)
    out = []
    for c in sorted(set(labels.tolist())):
        members = np.where(labels == c)[0]
        top = vocab[np.asarray(words[members].mean(axis=0)).ravel().argsort()[::-1][:n_words]]
        centre = X[members].mean(axis=0)
        near = members[np.argsort(-(X[members] @ centre))[:n_near]]
        rest = np.setdiff1d(members, near)
        rand = rng.choice(rest, size=min(n_random, len(rest)), replace=False)
        out.append({"cluster": int(c), "size_dev": int(len(members)), "top_words": list(top),
                    "members": [{"user_id": ids[i], "kind": kind,
                                 "text": " ".join(texts[i].split()[:max_words])}
                                for kind, idx in (("near centre", near), ("random", np.sort(rand)))
                                for i in idx]})
    return out


# ============================================================================================
# 4. COMMAND-LINE ENTRY POINT
# `py src/kmeans_baseline.py <customers csv> [--embed st]` starts here.
# ============================================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("customers_csv")
    ap.add_argument("--embed", choices=["tfidf", "st"], default="tfidf")
    ap.add_argument("--k", default="8", help="one k (default 8), or a range like 4-10")
    ap.add_argument("--out", default=None,
                    help="output folder (default: results/<dataset>/method1_kmeans_bottom-up/<embed>[_seed<N>])")
    ap.add_argument("--seed", type=int, default=STUDY_SEED)
    a = ap.parse_args()

    split_csv = os.path.join(os.path.dirname(a.customers_csv), "split.csv")
    ids, texts, roles = load_customers(a.customers_csv, split_csv)
    dev = roles == "dev"
    dataset = os.path.basename(os.path.dirname(os.path.abspath(a.customers_csv)))
    out = a.out or os.path.join(ROOT, "results", dataset, "method1_kmeans_bottom-up",
                                EMBED_FOLDERS[a.embed] + (f"_seed{a.seed}" if a.seed != STUDY_SEED else ""))
    os.makedirs(out, exist_ok=True)
    print(f"{len(ids):,} customers ({dev.sum():,} dev, {(~dev).sum():,} test) from {a.customers_csv}")

    t0 = time.time()
    X, tfidf, words = embed(texts, dev, a.embed, a.seed)
    embed_s = time.time() - t0
    print(f"embedded with {a.embed} in {embed_s:.1f}s (fitted on dev)")

    lo, _, hi = a.k.partition("-")
    t0 = time.time()
    best, km, scores = fit_kmeans(X[dev], range(int(lo), int(hi or lo) + 1), a.seed)
    labels = km.predict(X)  # dev: same as km.labels_; test: nearest dev centre
    assert (labels[dev] == km.labels_).all()
    cluster_s = time.time() - t0
    print(f"k={best}; clustering took {cluster_s:.1f}s")

    with open(os.path.join(out, "scores.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["k", "silhouette_dev"])
        w.writerows((k, f"{s:.4f}") for k, s in scores.items())
    # the two standard files every method writes (src/run_record.py)
    counts = run_record.write_assignments(out, {u: f"Cluster {c}" for u, c in zip(ids, labels.tolist())},
                                          split_csv)
    run_record.write_run(
        out, method=1, name=f"k-means ({EMBED_FOLDERS[a.embed]})", approach="bottom-up",
        model="all-MiniLM-L6-v2" if a.embed == "st" else "TF-IDF + SVD (100)", seed=a.seed,
        settings={"k": best, "embed": a.embed, "fit_on": "dev", "tags_removed": True,
                  "silhouette_dev": round(float(scores[best]), 4),
                  # how clusters are described (clusters.md, naming_input.json for Method 2)
                  "top_words": TOP_WORDS, "near_centre": NEAR_CENTRE,
                  "random_members": RANDOM_MEMBERS, "max_words": MAX_WORDS,
                  "members_from": "dev"},
        steps=[run_record.laptop_step("embed", embed_s, fitted_on="dev"),
               run_record.laptop_step("cluster", cluster_s, fitted_on="dev", test="predict")],
        customers=counts)

    n_test = np.bincount(labels[~dev], minlength=best)
    dev_idx = np.where(dev)[0]
    L = [f"# k-means clusters ({a.embed}, k={best}, seed {a.seed})", "",
         f"Fit on {dev.sum():,} dev customers; {(~dev).sum():,} test customers assigned to the "
         f"nearest centre. Embed {embed_s:.1f}s | cluster {cluster_s:.1f}s | "
         f"silhouette on dev {scores[best]:.3f}", "",
         "Top words and examples come from dev customers only.", ""]
    for c in describe_clusters(km.labels_, X[dev], words[dev], tfidf,
                               [ids[i] for i in dev_idx], [texts[i] for i in dev_idx]):
        t = n_test[c["cluster"]]
        L += [f"## Cluster {c['cluster']}: {c['size']:,} dev ({c['size'] / dev.sum():.0%}), "
              f"{t:,} test ({t / (~dev).sum():.0%})",
              f"Top words: {', '.join(c['top_words'])}", "", "Closest to the centre (dev):"]
        L += [f"- `{uid}`: {snip}" for uid, snip in c["examples"]]
        L.append("")
    with open(os.path.join(out, "clusters.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    with open(os.path.join(out, "naming_input.json"), "w", encoding="utf-8") as f:
        json.dump(naming_input(km.labels_, X[dev], words[dev], tfidf, [ids[i] for i in dev_idx],
                               [texts[i] for i in dev_idx], a.seed), f, indent=1, ensure_ascii=False)
    print(f"wrote {out}: clusters.md, assignments.csv, run.json, scores.csv, naming_input.json")


if __name__ == "__main__":
    main()
