"""Elbow plot for Method 1 (k-means): training objective and silhouette for k = 2..15.

k is fixed at 8 by design (to match the 8 personas). This plot is supporting evidence only:
does the data have a natural "elbow", and where is it relative to 8?
(10-301 Lecture 25, k-means Q&A slide: pick k at the elbow of the training objective.)

Same features and settings as kmeans_baseline.py: tags removed, fit on the training
customers (role "dev" in split.csv) only, n_init=10 random restarts, seed 2026.
The objective is k-means inertia (within-cluster sum of squares, WCSS) on unit-length vectors.

Run from the project folder (persona-study):

    py src/elbow.py data/processed/beauty_and_personal_care/sample_customers.csv

Writes to results/<dataset>/method1_kmeans_bottom-up/elbow/: elbow.csv and elbow.png.
"""
import argparse
import csv
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kmeans_baseline import ROOT, STUDY_SEED, load_customers, embed  # noqa: E402

EMBEDS = (("tfidf", "TF-IDF + SVD"), ("st", "MiniLM embeddings"))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("customers_csv")
    ap.add_argument("--kmin", type=int, default=2)
    ap.add_argument("--kmax", type=int, default=15)
    ap.add_argument("--seed", type=int, default=STUDY_SEED)
    a = ap.parse_args()

    folder = os.path.dirname(os.path.abspath(a.customers_csv))
    dataset = os.path.basename(folder)
    out = os.path.join(ROOT, "results", dataset, "method1_kmeans_bottom-up", "elbow")
    os.makedirs(out, exist_ok=True)

    ids, texts, roles = load_customers(a.customers_csv, os.path.join(folder, "split.csv"))
    train = roles == "dev"  # "dev" in split.csv = the training set
    print(f"{train.sum():,} training customers")
    ks = list(range(a.kmin, a.kmax + 1))

    rows = []
    for method, name in EMBEDS:
        t0 = time.time()
        X, _, _ = embed(texts, train, method, seed=a.seed)
        X_train = X[train]
        for k in ks:
            km = KMeans(n_clusters=k, n_init=10, random_state=a.seed).fit(X_train)
            sil = silhouette_score(X_train, km.labels_)
            rows.append({"embedding": name, "k": k, "inertia": round(float(km.inertia_), 2),
                         "silhouette": round(float(sil), 4)})
            print(f"  {name:18s} k={k:2d}  inertia {km.inertia_:9.1f}  silhouette {sil:.3f}")
        print(f"  {name}: {time.time() - t0:.0f} s")

    with open(os.path.join(out, "elbow.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["embedding", "k", "inertia", "silhouette"])
        w.writeheader()
        w.writerows(rows)

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for col, (_, name) in enumerate(EMBEDS):
        r = [x for x in rows if x["embedding"] == name]
        for row, (key, label) in enumerate((("inertia", "Inertia (WCSS)"),
                                            ("silhouette", "Silhouette score"))):
            ax = axes[row][col]
            ax.plot(ks, [x[key] for x in r], marker="o", color="#3b6fb6")
            ax.axvline(8, color="#c0392b", linestyle="--", linewidth=1)
            ax.set_ylabel(label)
            ax.grid(alpha=0.3)
            if row == 0:
                ax.set_title(name)
                ax.text(8.2, ax.get_ylim()[1], "k = 8 (chosen)", va="top", color="#c0392b", fontsize=9)
            else:
                ax.set_xlabel("Number of clusters (k)")
    fig.suptitle(f"k-means on {train.sum():,} training customers: elbow and silhouette "
                 f"(seed {a.seed}, 10 restarts)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "elbow.png"), dpi=150)
    print("wrote", out)


if __name__ == "__main__":
    main()
