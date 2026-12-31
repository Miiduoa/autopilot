"""Compare release decisions under a common set of warning gaps. Labels enter only after decisions."""
import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_report, kitti_labels, parallax_clear as pc, parallax_audit_stream as stream
from openpilot.tools.corolla_sil import pixel_evidence, view_camera

RULES = ("drop", "quiet3", "hold", "patch", "deep", "hold_patch", "hold_deep")
REQUIRED = 3


def three(valid, source):
  """Require three consecutive receipts from three consecutive, distinct exposures."""
  active = np.zeros_like(valid)
  count = 0
  for t, (ok, i) in enumerate(zip(valid, source, strict=True)):
    if not ok or i < 0:
      count = 0
    elif not t or source[t-1] != i-1:
      count = 1
    else:
      count += 1
    active[t] = count >= REQUIRED
  return active


def policies(alert, source, patch, deep):
  n = len(alert)
  if (not n or any(v.shape != (n,) or v.dtype != bool for v in (alert, patch, deep))
      or source.shape != alert.shape or not np.issubdtype(source.dtype, np.integer)
      or (source < -1).any() or (source > np.arange(n)).any() or (np.diff(source[source >= 0]) <= 0).any()
      or np.any((patch & alert) | (deep & ~patch) | ((alert | patch) & (source < 0)))):
    raise ValueError("Invalid warning or evidence timing")
  retained = stream.retain(alert, source)
  live = {}
  for name, observations in (("quiet3", ~alert), ("patch", patch), ("deep", deep)):
    approved = three(observations, source)
    for wait in ((False,) if name == "quiet3" else (False, True)):
      held = np.zeros(n, bool)
      state = False
      for t in range(n):
        if alert[t]:
          state = True
        elif approved[t] and (not wait or not retained[t]):
          state = False
        held[t] = state
      live[("hold_" if wait else "") + name] = held
  return {"drop": alert, "hold": retained, **live}


def gaps(alert):
  """Disjoint alert-free runs immediately after a warning, including a trailing censored run."""
  for a in np.flatnonzero(alert[:-1] & ~alert[1:]):
    j = int(a)+1
    while j+1 < len(alert) and not alert[j+1]:
      j += 1
    yield int(a), j


def release(live, a, end):
  if not live[a]:
    raise ValueError("Missing initiating warning")
  window = live[a+1:end+1]
  if np.any(window[1:] & ~window[:-1]):
    raise ValueError("Cannot re-arm without a warning")
  return a+1+int(np.argmin(window)) if not np.all(window) else None


@dataclass(frozen=True)
class Truth:
  center: list[set[int]]
  close: list[set[int]]
  empty: np.ndarray


def truth(directory, key, seq):
  groups = view_camera.frames(directory, key, seq)
  center = [set() for _ in groups]
  close = [set() for _ in groups]
  for p in seq.people:
    if abs(p[6]) <= 1.2 and 0. < p[8] <= 20.:
      (center if p[8] >= 3. else close)[int(p[0])].add(int(p[1]))
  empty = np.array([not pixel_evidence.nearby(g) for g in groups])
  return Truth(center, close, empty)


def clean_run(empty, a, end):
  """First continuous clean interval in this gap. Keep even a single clean sample."""
  t = a+1
  while t <= end and not empty[t]:
    t += 1
  if t > end:
    return None, None
  last = t
  while last < end and empty[last+1]:
    last += 1
  return t, last


def ids(values):
  return "|".join(str(k) for k in sorted(values))


def details(scene, alarms, live):
  rows, events = [], {name: [] for name in RULES}
  for a, end in gaps(alarms):
    start, last = clean_run(scene.empty, a, end)
    row = {"alert": a, "end": end, "tail": int(end == len(alarms)-1), "at_alert": ids(scene.center[a]),
           "clean": start, "through": last}
    for name in RULES:
      t = release(live[name], a, end)
      row[name] = t
      if t is None:
        continue
      event = {"alert": a, "release": t, "ids": ids(scene.center[t]), "same": ids(set.intersection(*scene.center[a:t+1])),
               "close": ids(scene.close[t]), "empty": int(scene.empty[t])}
      for delay in (2, 5):
        u = t+delay
        event[f"occ{delay}"] = int(bool(scene.center[u])) if u < len(alarms) else None
      events[name].append(event)
    rows.append(row)
  return rows, events


def statistics(scene, alarms, rows, events, live, name):
  occupied = np.array([bool(c) for c in scene.center])
  seen = np.maximum.accumulate(alarms)
  block = live[name]

  def count(x):
    return int(np.sum(x))

  clean = [r for r in rows if r["clean"] is not None]
  prior = sum(r[name] is not None and r[name] < r["clean"] for r in clean)
  ready = [r[name]-r["clean"] for r in clean if r[name] is not None and r["clean"] <= r[name] <= r["through"]]
  return {"rule": name, "gaps": len(rows), "tail": sum(r["tail"] for r in rows), "release": len(events),
          "occupied": sum(bool(e["ids"]) for e in events), "same": sum(bool(e["same"]) for e in events),
          "close": sum(bool(e["close"]) for e in events), "empty": sum(e["empty"] for e in events),
          **{f"valid{lag}": sum(e[f"occ{lag}"] is not None for e in events) for lag in (2, 5)},
          **{f"occ{lag}": sum(e[f"occ{lag}"] or 0 for e in events) for lag in (2, 5)},
          "clean": len(clean), "prior": prior, "ready": len(ready), "late": len(clean)-prior-len(ready),
          "delay_sum": sum(ready), "max_delay": max(ready, default=None), "armed": count(seen), "occupied_frames": count(seen & occupied),
          "unprotected": count(seen & occupied & ~block), "empty_frames": count(seen & scene.empty),
          "blocked_empty": count(block & scene.empty)}


def exits(scene, live):
  """Ground-truth-driven recovery denominator, independent of alarm boundaries or later re-arming."""
  occupied = np.array([bool(v) for v in scene.center])
  for a, end in gaps(occupied):
    first, last = clean_run(scene.empty, a, end)
    if first is None:
      continue
    row = {"last_occupied": a, "ids": ids(scene.center[a]), "end": end, "clean": first, "through": last}
    for rule in RULES:
      row[rule] = next((i for i in range(first, last+1) if not live[rule][i]), None)
    yield row


def stages(raw, warning, signals, selected, scene):
  """Audit evidence loss before any temporal decision. No future frames needed for masks."""
  origin = pc.arrivals(len(warning))
  decoded = []
  for name in ("near", "far", "obstruction"):
    values = np.array([int(v) if v != "-" else -1 for v in raw[name].split("|")])
    if (values.shape != warning.shape or (values < -1).any()
        or not np.array_equal(values < 0, (origin < 0) | (np.arange(len(values)) == 0))):
      raise ValueError("Incomplete frame evidence")
    decoded.append(values)
  near, far, veto = decoded
  clear = ~warning & (near >= pc.PATCH) & (veto == 0)
  np.testing.assert_array_equal(clear, selected[0])
  np.testing.assert_array_equal(clear & (far >= pc.DEEP), selected[1])
  valid = (origin >= 0) & (np.arange(len(warning)) > 0)
  silent = valid & ~warning
  low = silent & (near >= pc.PATCH)
  filters = {"valid": valid, "silent": silent, "near": low, "veto": low & (veto > 0),
             "patch": clear, "deep": selected[1]}
  occupied = np.array([bool(c) for c in scene.center])
  missing = np.flatnonzero(occupied & ~warning & (np.arange(len(warning)) > 0))
  misses = [{"seq": int(signals["seq"]), "receipt": t, "source": origin[t], "ids": ids(scene.center[t]),
             "source_ids": ids(scene.center[origin[t]]) if origin[t] >= 0 else None, "near": near[t], "far": far[t],
             "obstruction": veto[t], "patch": int(clear[t]), "deep": int(selected[1][t])} for t in missing]
  return misses, [{"seq": int(signals["seq"]), "stage": label, "frames": int(mask.sum()), "occupied": int((mask & occupied).sum()),
           "empty": int((mask & scene.empty).sum())} for label, mask in filters.items()]


def positions(rows, people):
  """Compare each currently missed central person against their own capture-time annotation, when available."""
  lookup = {(int(p[0]), int(p[1])): (round(float(p[6]), 5), round(float(p[8]), 5)) for p in people}
  for row in rows:
    for person in map(int, row["ids"].split("|")):
      t, before = row["receipt"], row["source"]
      x, z = lookup[t, person]
      old_x, old_z = lookup.get((before, person), (None, None))
      yield {"seq": row["seq"], "receipt": t, "source": before, "id": person, "x": x, "z": z, "old_x": old_x, "old_z": old_z}


def run(directory, reports, data):
  alarms = pc.warnings(reports)
  signals = bound_report.read(data/"parallax_clear_signals.csv")
  if len(signals) != len(alarms) or {int(r["seq"]) for r in signals} != alarms.keys():
    raise ValueError("Missing or repeated sequence")
  decisions, views = {}, {}
  for r in signals:
    k = int(r["seq"])
    if any(set(r[field])-set("01") for field in ("patch", "deep")):
      raise ValueError("Malformed decision")
    selected = [np.array([v == "1" for v in r[field]]) for field in ("patch", "deep")]
    views[k] = (r, selected)
    decisions[k] = policies(np.array(alarms[k]), pc.arrivals(len(alarms[k])), *selected)

  records = bound_report.read(data/"parallax_clear_views.csv")
  by_key = {int(r["seq"]): r for r in records}
  if len(by_key) != len(records) or by_key.keys() != views.keys():
    raise ValueError("Inconsistent evidence")
  labels = kitti_labels.load(directory)
  summary, intervals, transitions, counts, departed, lost, people = [], [], [], [], [], [], []
  for key, live in decisions.items():
    scene, raw = truth(directory, key, labels[key]), np.array(alarms[key])
    missed, levels = stages(by_key[key], raw, *views[key], scene)
    counts.extend(levels)
    lost.extend(missed)
    people.extend(positions(missed, labels[key].people))
    departed.extend({"seq": key, **r} for r in exits(scene, live))
    windows, events = details(scene, raw, live)
    intervals.extend({"seq": key, **w} for w in windows)
    for name in RULES:
      summary.append({"seq": key, **statistics(scene, raw, windows, events[name], live, name)})
      transitions.extend({"seq": key, "rule": name, **e} for e in events[name])
  return {"summary": summary, "gaps": intervals, "events": transitions, "stages": counts, "exits": departed, "misses": lost, "positions": people}


def main():
  cli = argparse.ArgumentParser(description=__doc__)
  cli.add_argument("directory", type=Path)
  for field in ("reports", "data", "out"):
    cli.add_argument("--"+field, type=Path, required=True)
  args = cli.parse_args()
  args.out.mkdir(exist_ok=True, parents=True)
  for name, rows in run(args.directory, args.reports, args.data).items():
    pc.write(args.out/f"parallax_clear_{name}.csv", rows)


if __name__ == "__main__":
  main()
