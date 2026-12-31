"""Desktop only. Rebuild intermittent skew receipts, preserve alert provenance at duplicate exposure gaps."""
import argparse
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_report, kitti_labels, kitti_motion, moving_trace, parallax_edge_grid as edge
from openpilot.tools.corolla_sil import parallax_audit_images as images, parallax_audit_stream as stream, parallax_audit_timing as timing
from openpilot.tools.corolla_sil import parallax_motion as pm, pixel_depth as pd, view_camera


def bridge(flags, left, right):
  """Carry an unaged positive over one duplicate exposure only. Never emit a new observation or refresh its timestamp."""
  t = np.arange(len(flags))
  if (flags.ndim != 1 or flags.dtype != bool or left.shape != t.shape or right.shape != t.shape
      or not all(np.issubdtype(x.dtype, np.integer) for x in (left, right)) or (flags & (left < 0)).any()
      or np.any((left >= 0) & (left != right)) or np.any((right < -1) | (right > t) | (left < -1))
      or np.any((right >= 0) & (right < t-1)) or np.any(np.diff(left[left >= 0]) <= 0)):
    raise ValueError("Invalid exposure schedule")
  covered = flags.copy()
  stamps = left.copy()
  for i in range(1, len(t)):
    if left[i] < 0 and right[i] == i-1 and left[i-1] == i-1 and flags[i-1]:
      covered[i] = True
      stamps[i] = i-1
  return covered, stamps


def observe(grids, poses, right, rule):
  left, _ = stream.plan(right, np.zeros(len(right)), rule)
  observations = stream.observe(left, right, grids, {}, poses)
  codes = np.array([int(surface) + 2 * int(row is not None and row.plus.any()) for row, surface in observations])
  codes[0] = 0
  return codes, left


def counts(flags, held, present, empty, no_ped):
  def count(mask):
    return int(mask[1:].sum())
  return {"frames": len(flags)-1, "positive": count(present), "empty": count(empty), "no_ped": count(no_ped), "alert": count(flags),
          "covered": count(present & flags), "empty_alert": count(empty & flags), "held": count(held), "held_covered": count(present & held),
          "held_empty": count(empty & held), "held_no_ped": count(no_ped & held)}


def study(directory, cache, reports):
  old = {(int(r["seq"]), r["rule"]): r for r in bound_report.read(reports/"parallax_audit_summary.csv")
         if r["case"] == "blocks" and r["method"] == "plus" and r["rule"] in ("stamp", "blind")}
  labels = kitti_labels.load(directory)
  motions = kitti_motion.load(directory, pd.LEFT)
  scores, changes, timelines = [], [], []
  for key in pd.LEFT:
    seq, poses = labels[key], motions[key].integrated
    grids = edge.load(cache, key)
    right = images.offsets(seq.frames, "blocks")
    blind, full = observe(grids, poses, right, "blind")
    stamp, left = observe(grids, poses, right, "stamp")
    guard, origin = bridge(stamp > 0, left, right)
    held = stream.retain(stamp > 0, left)
    if not np.array_equal(held, stream.retain(guard, origin)):
      raise ValueError("A duplicate unexpectedly renewed an expiry")
    frames, _, present, empty, no_ped = timing.reference(seq, poses, view_camera.frames(directory, key, seq))
    rows = (("blind", blind > 0, full), ("stamp", stamp > 0, left), ("guard", guard, origin))
    timeline = {"seq": key, "blind": "".join(map(str, blind)), "stamp": "".join(map(str, stamp))}
    timelines.append(timeline)
    blind_hold = stream.retain(blind > 0, full)
    for rule, flags, stamps in rows:
      metrics = counts(flags, stream.retain(flags, stamps), present, empty, no_ped)
      if rule != "guard":
        moving_trace.verify(metrics, old.pop((key, rule)))
      scores.append({"seq": key, "rule": rule, **metrics, "no_ped_alert": int((flags & no_ped).sum())})
    changed = ((blind > 0) != (stamp > 0)) | (blind_hold != held) | (guard != (stamp > 0))
    for t in np.flatnonzero(changed):
      f = frames[t]
      central = f[(abs(f[:, 6]) <= pm.WIDTH) & (f[:, 8] >= 3.) & (f[:, 8] <= 20.)]
      phase = "duplicate" if left[t] < 0 else "aged" if left[t] < t else "recovery" if t % 40 == 0 else "fresh"
      changes.append({"seq": key, "t": t, "phase": phase, "left": left[t], "right": right[t], "blind": blind[t], "stamp": stamp[t], "guard": int(guard[t]),
                      "blind_hold": int(blind_hold[t]), "stamp_hold": int(held[t]), "ids": "|".join(map(str, central[:, 1].astype(int))),
                      "min_z_m": float(central[:, 8].min()) if len(central) else None, "kph": float(motions[key].speed[t]*3.6),
                      "empty": int(empty[t]), "no_ped": int(no_ped[t])})
  if old:
    raise ValueError("Incomplete previous study")
  return {"summary": scores, "changes": changes, "signals": timelines}


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  for field in ("cache", "reports", "out"):
    parser.add_argument("--"+field, type=Path, required=True)
  args = parser.parse_args()
  args.out.mkdir(exist_ok=True, parents=True)
  for name, table in study(args.directory, args.cache, args.reports).items():
    moving_trace.write(args.out / f"parallax_guard_{name}.csv", table)


if __name__ == "__main__":
  main()
