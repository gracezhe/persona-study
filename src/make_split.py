"""Save the customer ID list for the study and split it into dev (70%) and test (30%).

Every method (k-means, Quail, vLLM, the agent) reads customers from this one file,
so they all use exactly the same people.

- Split is stratified by review count (3-4, 5-9, 10+): each group is split 70/30
  on its own, so dev and test keep the same mix as the whole sample.
- IDs are sorted before shuffling, so the same seed always gives the same split,
  whatever order the input file is in.

Usage (from the persona-study folder):
    py src/make_split.py --category Beauty_and_Personal_Care --seed 2026

Writes data/processed/<category>/split.csv with columns user_id, num_reviews, group, role.
Standard library only.
"""
import argparse
import collections
import csv
import random
from pathlib import Path

GROUPS = ((3, 4, "3-4"), (5, 9, "5-9"), (10, None, "10+"))


def group_of(n):
    for lo, hi, name in GROUPS:
        if n >= lo and (hi is None or n <= hi):
            return name
    raise ValueError(f"customer has {n} reviews; sample should have 3+")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--category", default="Beauty_and_Personal_Care")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--dev-share", type=float, default=0.7)
    a = ap.parse_args()

    folder = Path("data/processed") / a.category.lower()
    with open(folder / "sample_customers.csv", encoding="utf-8", newline="") as f:
        csv.field_size_limit(2**31 - 1)
        counts = {r["user_id"]: int(r["num_reviews"]) for r in csv.DictReader(f)}

    by_group = collections.defaultdict(list)
    for uid in sorted(counts):
        by_group[group_of(counts[uid])].append(uid)

    rng = random.Random(a.seed)
    role = {}
    for _, _, name in GROUPS:
        ids = by_group[name]
        rng.shuffle(ids)
        n_dev = round(len(ids) * a.dev_share)
        role.update({u: "dev" for u in ids[:n_dev]})
        role.update({u: "test" for u in ids[n_dev:]})

    out = folder / "split.csv"
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["user_id", "num_reviews", "group", "role"])
        for uid in sorted(role):
            w.writerow([uid, counts[uid], group_of(counts[uid]), role[uid]])

    # checks: every customer exactly once, and the mix per role
    assert len(role) == len(counts) == len(set(role)), "customer count mismatch"
    print(f"wrote {out}  ({len(role):,} customers, seed {a.seed})")
    print(f"{'group':6s} {'dev':>14s} {'test':>14s}")
    for _, _, name in GROUPS:
        d = sum(1 for u in by_group[name] if role[u] == "dev")
        t = len(by_group[name]) - d
        print(f"{name:6s} {d:7,} ({d / (d + t):.0%}) {t:7,} ({t / (d + t):.0%})")
    dev = sum(r == "dev" for r in role.values())
    print(f"total  {dev:7,} ({dev / len(role):.0%}) {len(role) - dev:7,} ({(len(role) - dev) / len(role):.0%})")


if __name__ == "__main__":
    main()
