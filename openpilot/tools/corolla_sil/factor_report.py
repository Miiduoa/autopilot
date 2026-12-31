"""Reconcile matched monocular scale, lateral speed and control-input delay contrasts."""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path

from openpilot.tools.corolla_sil import bound_report, factor_replay as replay, moving_trace


def key(row):
  return (int(row["run"]), row["arm"], round(10*float(row["delay_s"])),
          float(row["lateral_m"]), float(row["depth_m"]), float(row["speed_scale"]))


def index(rows):
  expected = {(run, arm, delay, *s) for run, arm, delay, s in product(replay.RUNS, replay.ARMS, replay.DELAYS, replay.settings())}
  data = {}
  for r in rows:
    tag = key(r)
    if tag not in expected or tag[2]/10. != float(r["delay_s"]):
      raise ValueError("Unexpected or duplicate case")
    expected.remove(tag)
    for p in ("", "gps_"):
      mask = r[p+"mask"]
      if len(mask) != 7 or set(mask) - {"0", "1"} or bool(r[p+"contact_s"]) != (mask[3] == "1"):
        raise ValueError("Wrong nominal time score")
      for names in (("contact_s", "contact_id", "contact_type", "impact_kph"), ("shift_s", "shift_id", "shift_type", "shift_kph")):
        if len({bool(r[p+n]) for n in names}) != 1:
          raise ValueError("Incomplete first-contact data")
    data[tag] = r
  if expected:
    raise ValueError("Incomplete comparison grid")
  return data


def contrasts(data, run):
  """Each pair varies only the stated input. Joint effects are reported separately."""
  for h in (1.50, 1.90):
    for name, alt in (("depth", (1.70, h)), ("lateral", (h, 1.70)), ("both", (h, h))):
      yield name, h, [(data[run, arm, d, *replay.NOMINAL], data[run, arm, d, *alt, 1.])
                      for arm, d in product(replay.ARMS, replay.DELAYS)]
  for scale in (.75, 1.25):
    yield "speed", scale, [(data[run, arm, d, h, h, 1.], data[run, arm, d, h, h, scale])
                           for arm, d, h in product(replay.ARMS, replay.DELAYS, replay.perturb.HEIGHTS)]
  for delay in (3, 5):
    yield "delay", delay/10., [(data[run, arm, 2, *s], data[run, arm, delay, *s]) for arm, s in product(replay.ARMS, replay.settings())]


def compare(pairs, prefix, shifted):
  metric = prefix + ("shift_kph" if shifted else "impact_kph")
  who = prefix + ("shift_id" if shifted else "contact_id")
  counts = Counter()
  for a, b in pairs:
    before, after = bool(a[who]), bool(b[who])
    counts["before"] += before
    counts["after"] += after
    counts["added"] += after and not before
    counts["removed"] += before and not after
    if before and after:
      if a[who] != b[who]:
        counts["other"] += 1
      else:
        delta = float(b[metric])-float(a[metric])
        counts["slower" if delta < 0 else "faster" if delta > 0 else "equal"] += 1
    if not shifted and not prefix:
      counts["first_changed"] += a["wait_s"] != b["wait_s"]
      counts["peak_changed"] += a["peak_decel"] != b["peak_decel"]
  keys = ("before", "after", "added", "removed", "other", "slower", "faster", "equal")
  return {"pairs": len(pairs), **{k: counts[k] for k in keys},
          **{k: counts[k] if not shifted and not prefix else None for k in ("first_changed", "peak_changed")}}


def summary(rows):
  data = index(rows)
  return [{"run": run, "factor": name, "value": value, "pose": "gps" if prefix else "integrated",
           "offset_ms": replay.SHIFT*1000 if shifted else 0., **compare(pairs, prefix, shifted)}
          for run in replay.RUNS for name, value, pairs in contrasts(data, run)
          for prefix, shifted in product(("", "gps_"), (False, True))]


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--replay", type=Path, required=True)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  if args.csv.suffix != ".csv" or args.csv.resolve() == args.replay.resolve():
    parser.error("Expected separate CSV output")
  moving_trace.write(args.csv, summary(bound_report.read(args.replay)))


if __name__ == "__main__":
  main()
