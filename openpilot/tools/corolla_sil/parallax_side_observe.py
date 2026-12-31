"""Collect side-window records. Geometry is retrospective. Stereo predictor consumes grids and poses only."""
import argparse
from collections import Counter
from itertools import groupby
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_report, camera_stereo, kitti_labels, kitti_motion, moving_trace, parallax_grid as pg
from openpilot.tools.corolla_sil import parallax_edge_grid as edge, parallax_evidence as pe, parallax_misses, parallax_side as side
from openpilot.tools.corolla_sil import pixel_depth as pd, view_camera


def recorded(grid, motion, people, expected):
  """Index the same complete synchronous predictor as before. Truth only matches predictions after each step."""
  model = parallax_misses.Predictor()
  count = Counter()
  result = {}
  for t, (g, pose) in enumerate(zip(grid, motion.integrated, strict=True)):
    row = model.step(g, pose)
    if t == 0:
      continue
    truth = people[people[:, 0] == t]
    assignment = pe.pair(row.local, truth)
    surface = bool((g[pg.MIDDLE] >= pd.MIN_AREA).any())
    any_alert = surface or bool(row.plus.any())
    count.update(frames=1, peaks=len(row.plus), assignments=len(assignment), forecasts=int(row.plus.sum()), alert=int(any_alert))
    for j, person in enumerate(truth):
      i = assignment.get(j)
      peak = 0 if i is None else 1+int(row.plus[i])
      result[t, int(person[1])] = (peak, int(any_alert))
  moving_trace.verify(dict(count), expected)
  return result


def zone(person):
  if person is None:
    return "end"
  if person[8] >= 8.:
    return "far"
  return "L" if person[6] < -1.2 else "R" if person[6] > 1.2 else "mid"


def episodes(person):
  """Maximal contiguous near-side segments, retaining both labelled neighbours and any central tail."""
  if len(person) and (np.diff(person[:, 0]) != 1).any():
    raise ValueError("Discontinuous annotation")
  groups = [(name, np.asarray(list(rows))) for name, rows in groupby(person, zone)]
  for j, (name, rows) in enumerate(groups):
    if name in ("L", "R"):
      before = groups[j-1][0] if j else "end"
      after, tail = groups[j+1] if j+1 < len(groups) else ("end", [])
      yield name, rows, before, after, tail if after == "mid" else []


def bits(observations, pid, rows, index):
  return "".join(str(observations.get((int(p[0]), pid), ("-", "-"))[index]) for p in rows)


def analyze(key, scenes, left, right, person, observations):
  pid = int(person[0, 1])
  for name, rows, before, after, tail in episodes(person):
    geometry, dense = [], []
    for p in rows:
      scene = scenes[int(p[0])]
      i = side.identify(scene, p)
      geometry.append(side.assess(scene, i, left, right))
      dense.append(side.assess(scene, i, left, right, n=10, compare=False))
    yield {"seq": key, "id": pid, "side": name, "start": int(rows[0, 0]), "end": int(rows[-1, 0]),
           "before": before, "after": after, "x0": float(rows[0, 6]), "z0": float(rows[0, 8]),
           "x1": float(rows[-1, 6]), "z1": float(rows[-1, 8]), "min_z": float(rows[:, 8].min()),
           "stage": "".join(g.stage for g in geometry), "dense": "".join(g.stage for g in dense),
           "eyes": "".join(str(int(g.left_free)+2*int(g.right_free)) for g in geometry),
           "percent": "".join(f"{round(100*g.clear/g.searched):02x}" if g.searched else "--" for g in geometry),
           "occlusion": "".join(str(int(p[10])) for p in rows), "device": "".join(f"{g.device:x}" for g in geometry),
           "peak": bits(observations, pid, rows, 0), "alarm": bits(observations, pid, rows, 1),
           "mid_peak": bits(observations, pid, tail, 0), "mid_alarm": bits(observations, pid, tail, 1)}


def run(directory, cache, reports):
  labels = kitti_labels.load(directory)
  motions = kitti_motion.load(directory, pd.LEFT)
  expected = {int(r["seq"]): r for r in bound_report.read(reports/"parallax_misses_summary.csv") if (r["method"], r["mode"]) == ("plus", "sync")}
  windows = []
  for key, seq in labels.items():
    observations = {}
    if key in motions:
      observations = recorded(edge.load(cache, key)[0], motions[key], seq.people, expected.pop(key))
    scenes = view_camera.frames(directory, key, seq)
    pair = camera_stereo.projections(directory/"data_tracking_calib.zip", key)
    for pid in np.unique(seq.people[:, 1]):
      person = seq.people[seq.people[:, 1] == pid]
      windows.extend(analyze(key, scenes, *pair, person, observations))
    print(key, len(windows), flush=True)
  if expected or sum(r["end"]-r["start"]+1 for r in windows) != sum(sum(zone(p) in ("L", "R") for p in seq.people) for seq in labels.values()):
    raise ValueError("Incomplete source comparison or time coverage")
  return windows


def main():
  cli = argparse.ArgumentParser(description=__doc__)
  cli.add_argument("directory", type=Path)
  for name in ("cache", "reports", "out"):
    cli.add_argument("--"+name, type=Path, required=True)
  args = cli.parse_args()
  args.out.mkdir(exist_ok=True, parents=True)
  moving_trace.write(args.out/"parallax_side_windows.csv", run(args.directory, args.cache, args.reports))


if __name__ == "__main__":
  main()
