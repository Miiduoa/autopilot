"""Paired audit of widening the right-hand crop of both rectified cameras."""
import argparse
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_report, camera_stereo, kitti_labels, kitti_motion, moving_trace
from openpilot.tools.corolla_sil import parallax_edge_grid as edge, parallax_evidence as pe, parallax_grid as pg
from openpilot.tools.corolla_sil import parallax_motion as pm, pixel_depth as pd, pixel_evidence, view_camera

EDGES = (1056, edge.RIGHT_EDGE)


def exposure(row, matrices):
  """Area of left GT box and horizontal projections of its 3D bottom centre, for scoring only."""
  left, top, right, bottom = row[2:6]
  if not np.isfinite(row).all() or right <= left or bottom <= top or row[8] <= 0:
    raise ValueError("Invalid person")
  q = np.array(matrices) @ np.append(row[6:9], 1.)
  if q.shape != (2, 3) or not np.isfinite(q).all() or min(q[:, 2]) <= 0:
    raise ValueError("Invalid projection")
  u = q[:, 0]/q[:, 2]
  height = max(0., min(370., bottom)-max(98., top))
  result = {}
  for name, stop in zip(("old", "new"), EDGES, strict=True):
    width = max(0., min(stop, right)-max(96., left))
    result[name+"_fraction"] = float(width*height/((right-left)*(bottom-top)))
    result[name+"_both_x"] = int(np.all((96. <= u) & (u < stop)))
  return result


def predict(grid, pose, tracker, people):
  tracks = tracker.step(grid, pose).local(pose)
  tracks.xyz[:] = tracks.xyz.round(6)
  active = set(tracks.entering()[0])
  pairs = pe.pair(tracks, people)
  paired = {int(people[j, 1]): int(i in active) for j, i in pairs.items()}
  return paired, bool(active)


def events(key, data, motion, frames, groups, targets, cameras):
  """Pair the positive and negative cohorts by sequence, frame and person, never by inferred track ID."""
  trackers = [pm.Tracker(), pm.Tracker()]
  samples = []
  counts = {(category, tag): dict.fromkeys(("people", "none", "partial", "full", "both_x", "paired", "forecast"), 0)
            for category in ("central", "in", "out", "unknown") for tag in ("old", "new")}
  flips = {f"{key}_{side}": 0 for key in ("surface", "empty_surface", "empty_extra", "no_ped_extra", "in", "out", "unknown")
           for side in ("gain", "loss")}
  for t, people in enumerate(frames):
    predictions = [predict(g[t], motion[t], tracker, people) for g, tracker in zip(data, trackers, strict=True)]
    if t == 0:
      continue
    current = [bool((g[t, pg.MIDDLE] >= pd.MIN_AREA).any()) for g in data]
    extra = [signal and not now for (_, signal), now in zip(predictions, current, strict=True)]
    change(flips, "surface", *current)
    if not len(people):
      change(flips, "no_ped_extra", *extra)
    if not pixel_evidence.nearby(groups[t]):
      change(flips, "empty_surface", *current)
      change(flips, "empty_extra", *extra)
    for person in people:
      pid = int(person[1])
      category = targets.get((t, pid))
      if abs(person[6]) <= pm.WIDTH and 3. <= person[8] <= 20.:
        category = "central"
      if not category:
        continue
      projection = exposure(person, cameras)
      for tag, (pairs, _) in zip(("old", "new"), predictions, strict=True):
        summary = counts[category, tag]
        fraction = projection[tag+"_fraction"]
        summary["people"] += 1
        summary["none" if not fraction else "full" if fraction >= 1.-1e-10 else "partial"] += 1
        summary["both_x"] += projection[tag+"_both_x"]
        summary["paired"] += int(pid in pairs)
        summary["forecast"] += pairs.get(pid, 0)
      if category == "central":
        continue
      old, new = [pairs.get(pid, 0) for pairs, _ in predictions]
      change(flips, category, old, new)
      if category == "in" or old != new:
        samples.append({"seq": key, "frame": t, "id": pid, "label": category,
                        **projection, "old_pair": int(pid in predictions[0][0]), "new_pair": int(pid in predictions[1][0]),
                        "old_hit": old, "new_hit": new})
  return samples, flips, [{"seq": key, "label": label, "edge": EDGES[int(tag == "new")], **row} for (label, tag), row in counts.items()]


def change(counts, name, old, new):
  if old != new:
    counts[name+("_gain" if new else "_loss")] += 1


def study(directory, reports, prior, cache):
  reference = {(int(r["seq"]), r["mode"]): r for r in bound_report.read(reports/"parallax_summary.csv")}
  incoming = bound_report.read(reports/"parallax_incoming.csv")
  known = {(int(r["seq"]), int(r["frame"]), int(r["id"])): r for r in incoming}
  if len(known) != len(incoming):
    raise ValueError("Duplicate baseline")
  labels = kitti_labels.load(directory)
  motions = kitti_motion.load(directory, pd.LEFT)
  rows, detail, changes, exposures = [], [], [], []
  for key in pd.LEFT:
    seq, poses = labels[key], motions[key].integrated
    cameras = camera_stereo.projections(directory/"data_tracking_calib.zip", key)
    frames = [seq.people[seq.people[:, 0] == t] for t in range(seq.frames)]
    groups = view_camera.frames(directory, key, seq)
    targets = pe.future(poses, seq.people)
    data = (pg.load(prior, key), edge.load(cache, key))
    for lag, mode in enumerate(("sync", "skew")):
      pair = []
      for stop, grids in zip(EDGES, data, strict=True):
        metrics, samples = pe.evaluate(key, mode, frames, groups, grids[lag], poses, targets)
        if stop == EDGES[0]:
          moving_trace.verify(metrics, reference[key, mode])
          for sample in samples:
            moving_trace.verify(sample, known.pop((key, sample["frame"], sample["id"])))
        pair.append(metrics)
        rows.append({"edge": stop, **metrics})
      if not lag:
        details, delta, counts = events(key, [g[0] for g in data], poses, frames, groups, targets, cameras)
        for name in ("surface", "empty_surface", "empty_extra", "no_ped_extra", "in", "out", "unknown"):
          metric = name+"_hit" if name in ("in", "out", "unknown") else name
          if delta[name+"_gain"]-delta[name+"_loss"] != pair[1][metric]-pair[0][metric]:
            raise ValueError("Inconsistent paired result")
        detail.extend(details)
        exposures.extend(counts)
        changes.append({"seq": key, **delta})
      print(key, mode, [(r["in_hit"], r["out_hit"], r["empty_extra"]) for r in pair], flush=True)
  if known:
    raise ValueError("Incomplete original positive cohort")
  return rows, detail, changes, exposures


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  for name in ("reports", "prior", "cache", "out"):
    parser.add_argument("--"+name, type=Path, required=True)
  args = parser.parse_args()
  args.out.mkdir(parents=True, exist_ok=True)
  for name, rows in zip(("summary", "incoming", "changes", "exposure"), study(args.directory, args.reports, args.prior, args.cache), strict=True):
    moving_trace.write(args.out/f"parallax_edge_{name}.csv", rows)


if __name__ == "__main__":
  main()
