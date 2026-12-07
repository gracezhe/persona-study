"""The two files every method writes, so the evaluation reads all methods the same way.

    assignments.csv   user_id, role, persona: one row per customer (dev and test)
    run.json          what ran, with which settings, how long it took and what it cost

run.json has one entry per step in "steps" (e.g. Method 4: discover, tree, classify), and
"totals" adds them up. Per step:

    where              "laptop" or "modal-h100"
    wall_s             time the step took on that machine (for Quail: the query's AI time)
    boot_s, boot_kind  Quail model load time and "cold"/"warm" (Quail steps only)
    fresh_tokens, cached_tokens   Quail's token counts (cached = reused, not recomputed)
    usd_inference      Quail's GPU cost for the AI work (wall_s x GPU price); 0 on the laptop
    usd_modal_estimate Modal round trip x H100 price: an upper bound on what Modal billed,
                       since it also covers container start and model loading

Standard library only, so both the laptop scripts and quail_personas.py can use it.
"""
import csv
import datetime
import json
import os
import subprocess

H100_USD_PER_HOUR = 3.9492  # Quail's h100-sxm spec (quail/specs/data/devices/h100-sxm.toml), Modal pricing
STEP_FIELDS = ("wall_s", "boot_s", "fresh_tokens", "cached_tokens", "usd_inference", "usd_modal_estimate")


def read_roles(split_csv):
    """Return {user_id: role} from split.csv."""
    with open(split_csv, encoding="utf-8") as f:
        return {r["user_id"]: r["role"] for r in csv.DictReader(f)}


def write_assignments(folder, labels, split_csv):
    """Write assignments.csv from {user_id: persona}. Checks every customer is in split.csv
    and appears once; returns {"dev": n, "test": n} for the customers written."""
    roles = read_roles(split_csv)
    unknown = set(labels) - set(roles)
    assert not unknown, f"{len(unknown)} customers are not in {split_csv}, e.g. {next(iter(unknown))}"
    os.makedirs(folder, exist_ok=True)
    counts = {"dev": 0, "test": 0}
    with open(os.path.join(folder, "assignments.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["user_id", "role", "persona"])
        for user_id in sorted(labels):
            w.writerow([user_id, roles[user_id], labels[user_id]])
            counts[roles[user_id]] += 1
    return counts


def quail_step(name, report, round_trip_s=None, **extra):
    """Turn a Quail report (one region, or several in report['regions']) into a run.json step."""
    regions = report.get("regions") or [report]
    step = {"step": name, "where": "modal-h100",
            "wall_s": sum(r.get("wall_s") or 0 for r in regions),
            "boot_s": report.get("boot_s", regions[0].get("boot_s")),
            "boot_kind": report.get("boot_kind", regions[0].get("boot_kind")),
            "fresh_tokens": sum(r.get("fresh_tokens") or 0 for r in regions),
            "cached_tokens": sum(r.get("cached_tokens") or 0 for r in regions),
            "usd_inference": sum(r.get("usd_per_query") or 0 for r in regions),
            "usd_modal_estimate": (round_trip_s / 3600 * H100_USD_PER_HOUR) if round_trip_s else None,
            "ai_regions": len(regions)}
    step.update(extra)
    return step


def laptop_step(name, wall_s, **extra):
    """A step that ran on the laptop: no tokens, no GPU cost."""
    step = {"step": name, "where": "laptop", "wall_s": wall_s, "boot_s": None, "boot_kind": None,
            "fresh_tokens": 0, "cached_tokens": 0, "usd_inference": 0.0, "usd_modal_estimate": 0.0}
    step.update(extra)
    return step


def git_commit():
    """The current commit of the persona-study repo, with '+changes' if files are uncommitted."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root,
                              capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "src"], cwd=root,
                               capture_output=True, text=True).stdout.strip()
        return head + ("+changes" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def write_run(folder, method, name, approach, model, seed, settings, steps, customers, extra=None):
    """Write run.json. steps: list of laptop_step / quail_step dicts, in order."""
    totals = {k: sum(s.get(k) or 0 for s in steps) for k in STEP_FIELDS if k != "boot_s"}
    totals["boot_s"] = sum(s.get("boot_s") or 0 for s in steps)
    record = {"method": method, "name": name, "approach": approach, "model": model, "seed": seed,
              "customers": customers, "settings": settings, "steps": steps, "totals": totals,
              "created": datetime.datetime.now().isoformat(timespec="seconds"),
              "code_commit": git_commit()}
    if extra:
        record.update(extra)
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "run.json"), "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2, ensure_ascii=False)
    return record
