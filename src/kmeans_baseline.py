"""Classic baseline: group customers with k-means over their review histories.

Reads customers.csv (from build_tables.py), embeds each history, runs k-means for
several k, keeps the k with the best silhouette score, and writes to
results/<dataset>/kmeans_<embed>/:

    assignments.csv   user_id, cluster
    clusters.md       per cluster: size, top words, 3 example customers
    scores.csv        silhouette score for each k tried

Run from the project folder (persona-study):

    py src/kmeans_baseline.py data/processed/beauty_and_personal_care/sample_customers.csv
    py src/kmeans_baseline.py data/processed/beauty_and_personal_care/sample_customers.csv --embed st

--embed tfidf (default) needs scikit-learn only. --embed st uses the
all-MiniLM-L6-v2 sentence embedding model, which needs sentence-transformers.
The [date | brand | $price | stars] tags are removed before embedding, so groups
come from what customers write, not from brand names or ratings.

The functions (load_customers, embed, fit_kmeans, describe_clusters) can also be
imported from a notebook: `from kmeans_baseline import embed, fit_kmeans`.
"""
import argparse
import csv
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

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))
TAG = re.compile(r"^\[[^\]]*\]\s*", re.M)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def strip_tags(history):
    """Remove the [date | brand | $price | stars] line tags from a history cell."""
    return TAG.sub("", history)


def load_customers(path):
    """Return (user_ids, texts) from a customers csv, with tags removed."""
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    return [r["user_id"] for r in rows], [strip_tags(r["history"]) for r in rows]


def embed(texts, method="tfidf", seed=0):
    """Return (X, tfidf, words): unit-length vectors, the fitted TF-IDF, and its matrix.

    The TF-IDF matrix is always built, because describe_clusters uses it for top words.
    """
    tfidf = TfidfVectorizer(stop_words="english", min_df=3, max_df=0.5, sublinear_tf=True)
    words = tfidf.fit_transform(texts)
    if method == "tfidf":
        X = TruncatedSVD(n_components=100, random_state=seed).fit_transform(words)
    elif method == "st":
        from sentence_transformers import SentenceTransformer
        X = SentenceTransformer("all-MiniLM-L6-v2").encode(texts, batch_size=32, show_progress_bar=True)
    else:
        raise ValueError(f"unknown embed method: {method}")
    return normalize(X), tfidf, words


def fit_kmeans(X, ks=range(4, 11), seed=0):
    """Fit k-means for each k. Return (best_k, labels, {k: silhouette})."""
    scores, labels = {}, {}
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
        scores[k] = silhouette_score(X, km.labels_)
        labels[k] = km.labels_
        print(f"  k={k}: silhouette {scores[k]:.3f}")
    best = max(scores, key=scores.get)
    return best, labels[best], scores


def describe_clusters(labels, X, tfidf, words, ids, texts, n_words=15, n_examples=3):
    """Return a list of dicts: cluster, size, top_words, examples [(user_id, snippet)]."""
    vocab = np.array(tfidf.get_feature_names_out())
    out = []
    for c in sorted(set(labels.tolist())):
        members = np.where(labels == c)[0]
        top = vocab[np.asarray(words[members].mean(axis=0)).ravel().argsort()[::-1][:n_words]]
        centre = X[members].mean(axis=0)
        near = members[np.argsort(-(X[members] @ centre))[:n_examples]]
        out.append({
            "cluster": c,
            "size": len(members),
            "top_words": list(top),
            "examples": [(ids[i], " ".join(texts[i].split())[:400]) for i in near],
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("customers_csv")
    ap.add_argument("--embed", choices=["tfidf", "st"], default="tfidf")
    ap.add_argument("--k", default="4-10", help="one k, or a range like 4-10")
    ap.add_argument("--out", default=None,
                    help="output folder (default: results/<dataset>/kmeans_<embed>)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    ids, texts = load_customers(a.customers_csv)
    dataset = os.path.basename(os.path.dirname(os.path.abspath(a.customers_csv)))
    out = a.out or os.path.join(ROOT, "results", dataset, f"kmeans_{a.embed}")
    os.makedirs(out, exist_ok=True)
    print(f"{len(ids):,} customers from {a.customers_csv}")

    t0 = time.time()
    X, tfidf, words = embed(texts, a.embed, a.seed)
    embed_s = time.time() - t0
    print(f"embedded with {a.embed} in {embed_s:.1f}s")

    lo, _, hi = a.k.partition("-")
    t0 = time.time()
    best, labels, scores = fit_kmeans(X, range(int(lo), int(hi or lo) + 1), a.seed)
    cluster_s = time.time() - t0
    print(f"best k={best}; clustering took {cluster_s:.1f}s")

    with open(os.path.join(out, "scores.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["k", "silhouette"])
        w.writerows((k, f"{s:.4f}") for k, s in scores.items())
    with open(os.path.join(out, "assignments.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["user_id", "cluster"])
        w.writerows(zip(ids, labels.tolist()))

    L = [f"# k-means clusters ({a.embed}, k={best})", "",
         f"{len(ids):,} customers | embed {embed_s:.1f}s | cluster {cluster_s:.1f}s | "
         f"silhouette {scores[best]:.3f}", ""]
    for c in describe_clusters(labels, X, tfidf, words, ids, texts):
        L += [f"## Cluster {c['cluster']}: {c['size']:,} customers ({c['size'] / len(ids):.0%})",
              f"Top words: {', '.join(c['top_words'])}", "", "Closest to the centre:"]
        L += [f"- `{uid}`: {snip}" for uid, snip in c["examples"]]
        L.append("")
    with open(os.path.join(out, "clusters.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"wrote {out}: clusters.md, assignments.csv, scores.csv")


if __name__ == "__main__":
    main()
