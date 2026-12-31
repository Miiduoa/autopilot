"""Reconcile all dual-history desktop replays with their frozen single-history references."""
import argparse
from collections import Counter
import csv
from itertools import product
from pathlib import Path

MODES = {"extended": "crossing_replay", "confirmed": "crossing_checked"}
POLICIES = ("restore", "nearest")
COHORTS = ("approach", "control")


def read(path: Path):
  with path.open(newline="") as f:
    rows = list(csv.DictReader(f))
    if any(None in r or None in r.values() for r in rows):
      raise ValueError("Malformed CSV row")
    return rows


def align(reports: Path, rows: list[dict]):
  """Require paired identities and no reuse of scores across origins or policies."""
  refs = {}
  for mode, table in MODES.items():
    for r in read(reports / f"{table}.csv"):
      if r["extended"] == "True":
        key = mode, r["run"]
        if key in refs:
          raise ValueError("Duplicate reference")
        refs[key] = r
  expected = {(mode, run, policy) for mode, run in refs for policy in POLICIES}
  groups = {(m, p, c): [] for m, p, c in product(MODES, POLICIES, COHORTS)}
  for row in rows:
    mode, run, policy = row["mode"], row["run"], row["policy"]
    if (mode, run, policy) not in expected:
      raise ValueError("Unexpected or repeated comparison")
    expected.remove((mode, run, policy))
    prior = refs[mode, run]
    if any(row[k] != prior[k] for k in ("source", "method", "plant", "seq", "start", "end")):
      raise ValueError("Reference mismatch")
    if bool(row["first_s"]) != (int(row["total_changes"]) > 0):
      raise ValueError("Missing time of first intervention")
    if not row["first_s"] and any(row[k] != prior[k] for k in row.keys() & prior.keys()):
      raise ValueError("Evidence changed without intervention")
    if policy == "restore" and int(row["nearer_ticks"]) > 0:
      raise ValueError("Unexpected substitution of a forward line")
    eligible = int(prior["shadow_missing"]) + (int(prior["shadow_farther"]) if policy == "nearest" else 0)
    used = int(row["nearer_ticks"]) + int(row["restored"])
    if (used > 0) != (eligible > 0) or max(used, int(row["gps_changes"])) > int(row["total_changes"]):
      raise ValueError("Intervention does not match the unmodified path before first contact")
    for prefix in ("", "gps_"):
      hit = row[prefix+"contact"] == "True"
      mask = row[prefix+"contact_mask"]
      if (len(mask) != 25 or set(mask) - {"0", "1"} or hit != (mask[12] == "1") or
          hit != bool(row[prefix+"impact_kph"]) or hit != bool(row[prefix+"contact_s"])):
        raise ValueError("Inconsistent contact scoring")
    cohort = row["method"].split("_")[0]
    groups[mode, policy, cohort].append((prior, row))
  if expected or any(len(group) != (108 if key[-1] == "approach" else 48) for key, group in groups.items()):
    raise ValueError("Incomplete comparison matrix")
  return groups


def summarize(pairs, prefix: str) -> dict:
  counts: Counter = Counter()
  for before, after in pairs:
    hit, speed, person, mask = (prefix + k for k in ("contact", "impact_kph", "nearest_id", "contact_mask"))
    old, new = before[hit] == "True", after[hit] == "True"
    counts["initial"] += old
    counts["final"] += new
    counts["new"] += new and not old
    counts["removed"] += old and not new
    if old and new:
      if before[person] != after[person]:
        counts["other_person"] += 1
      else:
        delta = float(after[speed]) - float(before[speed])
        counts["faster" if delta > 0 else "slower" if delta < 0 else "equal"] += 1
    for a, b in zip(before[mask], after[mask], strict=True):
      counts["shift_added"] += a < b
      counts["shift_removed"] += b < a
    counts["diverged"] += bool(after["first_s"])
    used = int(after["gps_changes"]) if prefix else int(after["nearer_ticks"]) + int(after["restored"])
    counts["used"] += used > 0
    counts["ticks"] += used
  return {k: counts[k] for k in ("initial", "final", "new", "removed", "other_person", "faster", "slower", "equal",
                                 "shift_added", "shift_removed", "diverged", "used", "ticks")}


def summary(reports: Path, rows: list[dict]) -> list[dict]:
  return [{"mode": m, "policy": p, "cohort": c, "pose": "gps" if prefix else "integrated", "pairs": len(group),
           **summarize(group, prefix)}
          for (m, p, c), group in align(reports, rows).items() for prefix in ("", "gps_")]


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--replay", type=Path, required=True)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  if (args.csv.suffix != ".csv" or args.csv.resolve() == args.replay.resolve() or
      args.csv.resolve() in {(args.reports / (t + ".csv")).resolve() for t in MODES.values()}):
    parser.error("Expected separate CSV output")
  rows = summary(args.reports, read(args.replay))
  with args.csv.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
  main()
