"""Offline report interventions on run 104, scored at two annotation times.

Freeze tracking and confirmation first. Toggle only delivered additions, with
the original schedule always intact. A positive score lag delays every labeled
person relative to the replay. It never changes a capture, receipt or command.
"""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_owners, bound_response, camera_pedestrian, crossing_forecast, crossing_replay, crowd_score
from openpilot.tools.corolla_sil import kitti_labels, kitti_motion, kitti_moving, moving_eval, moving_projection, moving_recheck
from openpilot.tools.corolla_sil import moving_replay, moving_trace, occupancy_replay, occupancy_time, occupancy_warnings, receipt_trace
from openpilot.tools.corolla_sil.kitti_occupancy import LAG
from openpilot.tools.corolla_sil.moving_gate import BUMPER, Virtual
from openpilot.tools.corolla_sil.recovery_single import check_prefix

START, END = 900, 1058
DELAY = LAG + 3
SHIFT = .26111089  # published midpoint of a retrospective timing counterexample
FRAMES = (917, 920, 930, 931)  # additional deliveries through the shifted lateral entry


def variants(frames: np.ndarray, original: np.ndarray, confirmed: np.ndarray):
  """Two early reports x the rest, then the two late reports one at a time."""
  if original.shape != frames.shape or confirmed.shape != frames.shape or np.any(original & ~confirmed):
    raise ValueError("Inconsistent masks or missing ordinary reports")
  extra = confirmed & ~original
  if tuple(frames[extra & (frames <= FRAMES[-1])]) != FRAMES:
    raise ValueError("Unexpected early additions")
  for rest in (False, True):
    base = confirmed if rest else original
    for first, second in product((False, True), repeat=2):
      use = base.copy()
      for frame, include in zip(FRAMES[:2], (first, second), strict=True):
        use[extra & (frames == frame)] = include
      yield rest, use
    for frame in FRAMES[2:]:
      yield rest, base ^ (extra & (frames == frame))


def score(gt, result, lag, entry, z):
  """Score all people and independently check ID 86's longitudinal overlap at lateral entry."""
  front = result.cols["x"] + BUMPER
  event = occupancy_time.first_at(gt, front, lag)
  t = entry + lag
  relative = z - float(np.interp(t, result.t, front))
  overlap = relative - crowd_score.LOW[1]
  if (event is not None) != (0. <= overlap and relative <= crowd_score.HIGH[1]):
    raise ValueError("Outcome not explained by lateral entry")
  if event is not None and (event[1:] != (86, "side") or abs(event[0] - t) > 1e-8):
    raise ValueError("Unexpected earlier or different contact")
  return {"entry_s": t, "entry_kph": 3.6 * float(np.interp(t, result.t, result.cols["v_true"])),
          "rear_overlap_m": overlap, "contact": event is not None,
          "contact_id": event[1] if event else None, "contact_type": event[2] if event else None}


def selection(original, boxes, old, plan, result, decisions, end):
  """Trace both selection histories on this same trajectory before attaching owners."""
  x = result.cols["x"]
  before = receipt_trace.tag(original, old, x, bound_owners.shadow(old, x), end)
  after = receipt_trace.tag(boxes, plan, x, decisions, end)
  changed = [i for i, (a, b) in enumerate(zip(before, after, strict=True))
             if tuple(v.bound for v in a.chosen) != tuple(v.bound for v in b.chosen)]
  matched = [i for i, t in enumerate(after) if any(b.owner == 86 for b in t.chosen)]
  info = {"first86_s": matched[0] / 20. if matched else None, "last86_s": matched[-1] / 20. if matched else None,
          "changed_ticks": len(changed), "first_change_s": changed[0] / 20. if changed else None}
  for name, ticks in (("old", before), ("new", after)):
    chosen = ticks[changed[0]].chosen if changed else ()
    if len(chosen) > 1:
      raise ValueError("Ambiguous first line")
    b = chosen[0] if chosen else None
    info[name + "_frame"] = b.received + START - DELAY if b else None
    info[name + "_owner"] = b.owner if b else None
    info[name + "_depth_m"] = b.depth if b else None
    info[name + "_range_m"] = b.depth - float(x[5 * changed[0]]) if b else None
  return info


def investigate(directory: Path, cache: Path):
  seq = kitti_labels.load(directory)[19]
  motion = kitti_motion.load(directory, keys=[19])[19]
  scene = moving_replay.window(19, START, END, seq.people, motion)
  obs = kitti_moving.track(cache, 19, "square")
  cloud = moving_projection.points(seq.p2, obs)
  frames = cloud[:, 0].astype(int)
  pred = crossing_forecast.forecast(cloud, motion, START)
  checked = crossing_forecast.confirmed(cloud, pred)
  base, full = (camera_pedestrian.shift(s, 3) for s in crossing_replay.schedules(cloud, motion, START, END, require_prior=True))
  options = list(variants(frames, pred.original, checked))
  # Assignments are used only to trace the already frozen anonymous plans.
  owner = moving_eval.owners(seq, obs)
  old = Virtual(base, False, stopped_hold=12, recheck=True)
  original = occupancy_warnings.reports(cloud, pred, pred.original, owner, START, len(old), DELAY)
  baseline = None
  for rest, mask in options:
    chosen = tuple(f for f in FRAMES if np.any(mask & ~pred.original & (frames == f)))
    levels = list(full if rest else base)
    for f in FRAMES:
      j = f - START + DELAY
      levels[j] = (full if f in chosen else base)[j]
    plan = Virtual(tuple(levels), False, stopped_hold=12, recheck=True)
    metrics, result, decisions = moving_replay.execute(scene, plan, "nominal")
    camera_pedestrian.startup(result.cols["can_valid"], result.cols["enabled"])
    moving_recheck.audit(plan, result.cols["x"], decisions, float(result.t[-1]))
    if baseline is None:
      if plan != old or metrics["contact_id"] != 86 or metrics["contact_type"] != "side":
        raise ValueError("Missing original comparison")
      baseline = result
      entry = float(metrics["contact_s"])
      target = scene.gt[scene.gt[:, 1] == 86]
      z = float(np.interp(entry, target[:, 0] / 10., target[:, 8]))
    end = entry + SHIFT
    boxes = occupancy_warnings.reports(cloud, pred, mask, owner, START, len(old), DELAY)
    details = selection(original, boxes, old, plan, result, decisions, end)
    shadow = crossing_replay.shadow(old, result, decisions, end)
    first = shadow["first_difference_s"]
    if (first if first is not None and first <= end else None) != details["first_change_s"]:
      raise ValueError("Unexpected first difference")
    check_prefix(result, baseline, first)
    response = bound_response.changes(baseline, result, 0, end)
    spans = occupancy_time.windows(scene.gt, result.cols["x"] + BUMPER)
    row = {"run": 104, "rest": "confirmed" if rest else "original", **{f"f{f}": f in chosen for f in FRAMES},
           "shift_ms": SHIFT * 1000., "contact_lags_ms": occupancy_replay.describe(spans), **details,
           **{k: v for k, v in response.items() if k.endswith("_s")}}
    for prefix, lag in (("", 0.), ("shift_", SHIFT)):
      values = score(scene.gt, result, lag, entry, z)
      if values["contact"] != occupancy_time.includes(spans, lag):
        raise ValueError("Timing interval disagrees with contact scoring")
      row.update({prefix + k: v for k, v in values.items()})
      row[prefix + "lead_s"] = entry + lag - first if first is not None and first <= entry + lag else None
    yield row


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--cache", type=Path, required=True)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  if args.csv.suffix != ".csv":
    parser.error("Expected CSV output")
  rows = []
  for row in investigate(args.directory, args.cache):
    rows.append(row)
    print(len(rows), row["rest"], row["first_change_s"], row["shift_contact"], flush=True)
  args.csv.parent.mkdir(parents=True, exist_ok=True)
  moving_trace.write(args.csv, rows)


if __name__ == "__main__":
  main()
