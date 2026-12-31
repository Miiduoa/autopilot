"""Evaluate a causal stereo tracker against annotations, including future crossings and censored tracks."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import kitti_labels, kitti_motion, moving_trace, parallax_grid as pg
from openpilot.tools.corolla_sil import parallax_motion as pm, pixel_depth as pd, pixel_evidence, view_camera

MODES = ("sync", "skew", "fixed", "gps")
STEPS = int(pm.HORIZON*10)


def pair(tracks, truth):
  """One-to-one evaluation after inference. No ground truth can reach the tracking step."""
  dx = abs(tracks.xyz[:, 0, None]-truth[:, 6])/.35
  dz = abs(tracks.xyz[:, 2, None]-truth[:, 8])/np.maximum(.75, .1*truth[:, 8])
  return pm.associate(np.where((dx <= 1.) & (dz <= 1.), dx*dx + dz*dz, np.inf))


def future(poses, people):
  """Score continuous tracks only. Hold the current camera fixed, including heading."""
  target = {}
  for person in np.unique(people[:, 1]):
    rows = people[people[:, 1] == person]
    stamps = rows[:, 0].astype(int)
    if (np.diff(stamps) <= 0).any():
      raise ValueError("Track samples out of order or duplicate")
    world = np.einsum("nij,nj->ni", poses[stamps], np.column_stack((rows[:, 6:9], np.ones(len(rows)))))
    for i, t in enumerate(stamps):
      if not (pm.WIDTH < abs(rows[i, 6]) <= 6 and 3. <= rows[i, 8] <= 20.):
        continue
      count = min(STEPS, len(rows)-1-i)
      end = i+1+count
      breaks = np.flatnonzero(np.diff(stamps[i:end]) != 1)
      if len(breaks):
        count = int(breaks[0])
      xyz = world[i+1:i+1+count] @ np.linalg.inv(poses[t]).T
      entered = (abs(xyz[:, 0]) <= pm.WIDTH) & (xyz[:, 2] >= 3.) & (xyz[:, 2] <= 20.)
      target[int(t), int(person)] = "in" if entered.any() else "out" if count == STEPS else "unknown"
  return target


def evaluate(key, mode, frames, groups, grids, poses, targets):
  tracker = pm.Tracker()
  summary, links, events = Counter(), {}, []
  for t, (people, group, grid, pose) in enumerate(zip(frames, groups, grids, poses, strict=True)):
    local = tracker.step(grid, pose).local(pose)
    # Remove only roundoff from changing axes and back to the original grid.
    local.xyz[:] = local.xyz.round(6)
    if t == 0:
      continue
    pairs = pair(local, people)
    prediction = set(local.entering()[0])
    central = (abs(local.xyz[:, 0]) <= pm.WIDTH) & (abs(local.velocity[:, 0]) >= .45)
    alert = bool(central.any())
    backstop = bool((grid[pg.MIDDLE] >= pd.MIN_AREA).any())
    empty = not pixel_evidence.nearby(group)
    inside = (abs(people[:, 6]) <= pm.WIDTH) & (people[:, 8] >= 3.) & (people[:, 8] <= 20.)
    positive = bool(inside.any())
    summary.update(frames=1, positive=int(positive), empty=int(empty), surface=int(backstop), motion=int(alert),
                   surface_hit=int(positive and backstop), motion_hit=int(positive and alert),
                   empty_surface=int(empty and backstop), empty_motion=int(empty and alert),
                   empty_extra=int(empty and not backstop and bool(prediction)),
                   people=int(inside.sum()), peaks=len(local.ids), assignments=len(pairs), forecasts=len(prediction),
                   no_ped=int(not len(people)), no_ped_forecast=int(not len(people) and bool(prediction)),
                   no_ped_extra=int(not len(people) and not backstop and bool(prediction)))
    for j, person in enumerate(people):
      pid = int(person[1])
      i = pairs.get(j)
      if i is not None:
        track = int(local.ids[i])
        if track in links:
          summary.update(repeat=1, switches=int(links[track] != pid))
        links[track] = pid
        if inside[j]:
          summary.update(aligned=1, mobile=int(central[i]))
      category = targets.get((t, pid))
      if category is None:
        continue
      predicted = i in prediction
      summary.update({category: 1, category+"_pair": int(i is not None), category+"_hit": int(predicted)})
      if mode == "sync" and category == "in":
        events.append({"seq": key, "frame": t, "id": pid, "paired": int(i is not None), "predicted": int(predicted),
                       "track": None if i is None else int(local.ids[i]), "vx": None if i is None else float(local.velocity[i, 0])})
  fields = ("frames", "positive", "empty", "surface", "motion", "surface_hit", "motion_hit", "empty_surface", "empty_motion",
            "empty_extra", "people", "peaks", "assignments", "repeat", "switches", "aligned", "mobile", "forecasts",
            "no_ped", "no_ped_forecast", "no_ped_extra", "in", "in_pair", "in_hit", "out", "out_pair", "out_hit",
            "unknown", "unknown_pair", "unknown_hit")
  return {"seq": key, "mode": mode, **{k: summary[k] for k in fields}}, events


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  truth = kitti_labels.load(args.directory)
  motions = kitti_motion.load(args.directory, pd.LEFT)
  rows, events = [], []
  for key in pd.LEFT:
    seq, motion = truth[key], motions[key]
    grids = pg.load(args.out, key)
    targets = future(motion.integrated, seq.people)
    groups = view_camera.frames(args.directory, key, seq)
    frames = [seq.people[seq.people[:, 0] == t] for t in range(seq.frames)]
    for mode in MODES:
      poses = motion.gps if mode == "gps" else motion.integrated
      if mode == "fixed":
        poses = np.broadcast_to(np.eye(4), poses.shape)
      data = grids[int(mode == "skew")]
      row, samples = evaluate(key, mode, frames, groups, data, poses, targets)
      rows.append(row)
      events.extend(samples)
      print(key, mode, row["in_hit"], row["out_hit"], row["switches"], flush=True)
  moving_trace.write(args.out/"parallax_summary.csv", rows)
  moving_trace.write(args.out/"parallax_incoming.csv", events)


if __name__ == "__main__":
  main()
