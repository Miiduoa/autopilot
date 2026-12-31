"""Cohort, evidence and annotation checks. Only evaluate after forming each near-field candidate."""
import argparse
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_report, kitti_labels, kitti_motion, parallax_clear as pc
from openpilot.tools.corolla_sil import parallax_clear_score as prior, parallax_near as near, pixel_depth as pd


def conditions(rows, motion, alerts, signal, original):
  t = np.arange(len(motion.speed))
  source = pc.arrivals(len(t))
  slow = (motion.speed < near.SLOW) & (t > 0)
  paired = slow & (source >= 0)
  stamps = np.flatnonzero(paired)
  if (len(rows) != len(stamps) or [int(r["t"]) for r in rows] != list(stamps)
      or [int(r["source"]) for r in rows] != list(source[paired])):
    raise ValueError("Missing or mismatched receipt")
  low, high = (np.zeros((len(t), *near.SHAPE), bool) for _ in range(2))
  for field, layer in (("low", low), ("high", high)):
    for r in rows:
      layer[int(r["t"])] = near.unpack(r[field])
      if (r[field+"_m"] and not 2.5 <= float(r[field+"_m"]) <= 8.) or (not r[field+"_m"] and layer[int(r["t"])].any()):
        raise ValueError("Invalid depth evidence")
  patch = np.array([c == "1" for c in signal["patch"]])
  deep = np.array([c == "1" for c in signal["deep"]])
  veto = np.array([v not in ("-", "0") for v in original["obstruction"].split("|")])
  alert = np.asarray(alerts)
  if (patch & ((source < 0) | veto | alert)).any() or (deep & ~patch).any():
    raise ValueError("Unexpected original candidate")
  complete = low.all(axis=(1, 2))
  # A restricted comparison, never a test of the missing first four metres.
  visible = low[:, near.DEPTHS[:-1] >= 6.5].all(axis=(1, 2))
  raised = high.any(axis=(1, 2))
  overlap = (high & low)[:, near.DEPTHS[:-1] >= 6.5].any(axis=(1, 2))
  accepted = patch & visible & ~raised
  return slow, paired, low, high, {
    "aged": (source < t), "alert": alert, "veto": veto, "patch": patch, "deep": deep,
    "any_low": low.any(axis=(1, 2)), "raised": raised, "overlap": overlap, "complete": complete, "visible": visible, "reduced": patch & visible,
    "strict": accepted, "patch3": prior.three(patch & paired, source), "strict3": prior.three(accepted, source),
  }


def evaluate(directory, reports, data):
  rows = bound_report.read(data/"parallax_near_views.csv")
  motions = kitti_motion.load(directory, pd.LEFT)
  alarms = pc.warnings(reports)
  patch = {int(r["seq"]): r for r in bound_report.read(reports/"parallax_clear_signals.csv")}
  old = {int(r["seq"]): r for r in bound_report.read(reports/"parallax_clear_views.csv")}
  if any(int(r["seq"]) not in motions for r in rows):
    raise ValueError("Unknown sequence")
  cameras, measured = {}, {}
  for k, motion in motions.items():
    subset = [r for r in rows if int(r["seq"]) == k]
    measured[k] = subset
    cameras[k] = conditions(subset, motion, alarms[k], patch[k], old[k])

  labels = kitti_labels.load(directory)
  summary, depths, actors, runs = [], [], [], []
  for key, (slow, paired, low, high, masks) in cameras.items():
    seq = labels[key]
    gt = prior.truth(directory, key, seq)
    source = pc.arrivals(seq.frames)
    person = np.zeros(seq.frames, bool)
    nearest = {}
    for row in seq.people:
      t = int(row[0])
      if abs(row[6]) <= 1.2 and 2.5 <= row[8] < 8.:
        person[t] = True
        if t not in nearest or row[8] < nearest[t][8]:
          nearest[t] = row
    occupied = np.array([bool(s) for s in gt.center])
    groups = {"all": paired, "empty": paired & gt.empty, "person": paired & person, "patch": paired & masks["patch"]}
    for group, use in groups.items():
      depth = [float(r["low_m"]) for r in measured[key] if r["low_m"] and use[int(r["t"])]]
      summary.append({"seq": key, "group": group, "slow": int(slow.sum()), "paired": int(paired.sum()),
                      "missing_person": int((slow & ~paired & person).sum()), "n": int(use.sum()),
                      "central": int((use & occupied).sum()), "clear": int((use & gt.empty).sum()),
                      "nearest_low": min(depth, default=None), **{k: int((use & v).sum()) for k, v in masks.items()}})
    for j, z in enumerate(near.DEPTHS[:-1]):
      floor = low[paired, j]
      raised = high[paired, j]
      depths.append({"seq": key, "z": z, "frames": len(floor), "low_cells": int(floor.sum()), "raised_cells": int(raised.sum()),
                     "both_cells": int((floor & raised).sum()), "any_low": int(floor.any(axis=1).sum()),
                     "full_low": int(floor.all(axis=1).sum()), "any_high": int(raised.any(axis=1).sum())})
    for t in np.flatnonzero(paired & person):
      person_row = nearest[int(t)]
      actors.append({"seq": key, "t": t, "id": int(person_row[1]), "x": round(float(person_row[6]), 3), "z": round(float(person_row[8]), 3),
                     **{k: int(masks[k][t]) for k in ("alert", "raised", "veto", "visible", "patch")}})
    for name in ("patch", "strict"):
      ok = paired & masks[name]
      for t in np.flatnonzero(ok & ~np.r_[False, ok[:-1]]):
        end = int(t)
        while end+1 < len(ok) and ok[end+1]:
          end += 1
        runs.append({"seq": key, "rule": name, "start": t, "end": end, "first_source": source[t], "empty": int(gt.empty[t:end+1].sum())})
  return {"summary": summary, "depth": depths, "people": actors, "runs": runs}


def main():
  cli = argparse.ArgumentParser(description=__doc__)
  cli.add_argument("directory", type=Path)
  for field in ("reports", "data", "out"):
    cli.add_argument("--"+field, type=Path, required=True)
  args = cli.parse_args()
  args.out.mkdir(exist_ok=True, parents=True)
  for name, rows in evaluate(args.directory, args.reports, args.data).items():
    pc.write(args.out/f"parallax_near_{name}.csv", rows)


if __name__ == "__main__":
  main()
