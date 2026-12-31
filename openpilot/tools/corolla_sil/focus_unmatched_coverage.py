"""Screen the supplemental plane check for lost warnings, without using labels for forecasting."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_report, crossing_other, edge_sources, focus_coverage, focus_new, focus_pair, focus_replay
from openpilot.tools.corolla_sil import focus_unmatched, kitti_labels, kitti_motion, moving_eval, moving_replay, moving_trace

POSITIVE = ("present", "soon", "later")


def capture(key, seq, motion, a, b, obs_a, obs_b, prior):
  selected = focus_pair.select(a, b, motion, seq.p2)
  trial = focus_unmatched.check(b, motion, seq.p2)
  base_mask = selected.prior & (selected.primary_z <= 35.)
  full = selected.confirmed & (selected.focus_z <= 35.)
  limited = full & trial.keep
  # Every decision is fixed. Association is one-to-one within each source.
  x, y = moving_eval.owners(seq, obs_a), moving_eval.owners(seq, obs_b)
  base = focus_coverage.matches(a, x, base_mask)
  steps = {(int(t), int(pid)): int(step) for (t, pid), step in
           zip(seq.people[:, :2], crossing_other.first_inside(seq, motion, 32), strict=True)}
  rows = []
  sets = []
  for mode, mask in (("confirmed", full), ("plane", limited)):
    extra = focus_coverage.matches(b, y, mask)
    matched = base | extra
    counters = Counter(edge_sources.category(steps[k]) for k in matched)
    positive = {k for k in matched if steps[k] >= 0}
    warnings = int(base_mask.sum()+mask.sum())
    unknown = int((base_mask & (x < 0)).sum() + (mask & (y < 0)).sum())
    repeated = len(base & extra)
    if warnings != len(matched)+unknown+repeated:
      raise ValueError("Inconsistent distinct label and box counts")
    row = {"seq": key, "mode": mode, "warnings": warnings, "unmatched": unknown, "repeat": repeated,
           **{k: counters[k] for k in edge_sources.GROUPS}, "hit_frames": len({t for t, _ in positive}),
           "unique_people": len({p for _, p in positive}), "moving_hits": sum(motion.speed[t] >= 5. for t, _ in positive)}
    if mode == "confirmed":
      moving_trace.verify({k: v for k, v in row.items() if k in prior}, prior)
    rows.append(row)
    sets.append(positive)
  before, after = sets
  if not after <= before:
    raise ValueError("Screen added a label")
  lost = []
  pred = trial.forecast
  for t, p in sorted(before-after):
    i, = np.flatnonzero(full & (y == p) & (b.frames == t))
    step = steps[t, p]
    lost.append({"seq": key, "frame": t, "person": p, "entry_frames": step, "speed_mps": float(motion.speed[t]),
                 "track": int(b.tracks[i]), "score": float(b.score[i]), "x_m": float(pred.x[i]),
                 "vx_mps": float(pred.vx[i]), "median_mps": float(pred.slope[i]),
                 "plane_vx_mps": float(trial.slope[i]), "plane_median_mps": float(trial.median[i]),
                 "next_kept_frames": next((j-t for j in range(t+1, t+step+1) if (j, p) in after), None),
                 "earlier_kept": any(person == p and j < t for j, person in after)})
  return rows, lost


def windows(key, seq, motion, a, b):
  for k, start, end in moving_replay.WINDOWS + focus_replay.CONTROLS:
    if key != k:
      continue
    flags = focus_pair.select(a, b, motion, seq.p2, start)
    checked = focus_unmatched.check(b, motion, seq.p2, start)
    for delay in (2, 3, 5):
      plans, _ = focus_unmatched.alternatives(a, b, flags, checked.keep, start, end, delay)
      counts = {name: sum(map(len, schedule)) for name, schedule in plans.items()}
      yield {"seq": key, "start": start, "end": end, "delay_s": delay/10., **counts,
             "as_prior": plans["plane"] == plans["prior"], "as_confirmed": plans["plane"] == plans["confirmed"]}


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  for key in ("cache", "small-cache", "focus", "extra", "reports", "out"):
    parser.add_argument("--"+key, type=Path, required=True)
  args = parser.parse_args()
  data = kitti_labels.load(args.directory)
  motion = kitti_motion.load(args.directory, keys=focus_coverage.KEYS)
  saved = bound_report.read(args.reports/"focus_coverage.csv")
  rows, losses, schedules = [], [], []
  for key in focus_coverage.KEYS:
    seq = data[key]
    if key in focus_new.SAMPLES:
      wide, center = focus_replay.streams(key, args.extra, args.extra)
    else:
      wide, center = focus_replay.streams(key, args.small_cache if key in (16, 17) else args.cache, args.focus)
    a, obs_a = focus_pair.track(wide, seq.frames, seq.p2)
    b, obs_b = focus_pair.track(center, seq.frames, seq.p2)
    old, = (r for r in saved if int(r["seq"]) == key and r["mode"] == "confirmed")
    current, missing = capture(key, seq, motion[key], a, b, obs_a, obs_b, old)
    rows.extend(current)
    losses.extend(missing)
    schedules.extend(windows(key, seq, motion[key], a, b))
    print(key, "dropped", len(missing), flush=True)
  moving_trace.write(args.out/"focus_unmatched_coverage.csv", rows)
  moving_trace.write(args.out/"focus_unmatched_losses.csv", losses)
  moving_trace.write(args.out/"focus_unmatched_windows.csv", schedules)


if __name__ == "__main__":
  main()
