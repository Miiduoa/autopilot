"""Repeat the 0013 stress case, changing only the synthetic observer. No external control."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import lattice, moving_trace, view_replay, view_stream, view_stress

PATTERNS = tuple("".join(p) for p in product("21", repeat=4))
EDITS = {str(pitch)+edge: (pitch, edge) for pitch in (2, 1) for edge in ("left", "top", "both")}
PHASES = {"x": (1, 0), "y": (0, 1), "xy": (1, 1)}
MODES = (*PATTERNS, *EDITS, *PHASES)


def edit(image, pitch, edge):
  """Post-render intervention on one known, unambiguous box in the first frame only."""
  before = {2: [642., 170., 670., 234.], 1: [643., 171., 670., 234.]}
  cols = {"left": [0], "top": [1], "both": [0, 1]}[edge]
  boxes = image.boxes.copy()
  index, = np.flatnonzero((boxes == before[pitch]).all(axis=1))
  boxes[index, cols] = np.array(before[3-pitch])[cols]
  return replace(image, boxes=boxes)


class Switch:
  """First three captures have individual pitch switches, then use one fixed pitch."""
  def __init__(self, world, mode):
    if mode not in PATTERNS and mode not in EDITS:
      raise ValueError("Unknown intervention")
    self.cameras = {i: lattice.camera(world, i) for i in (1, 2)}
    self.mode, self.frame = mode, 0

  def observe(self, scene, transform, min_height, min_fraction):
    i = self.frame
    self.frame += 1
    pitch = EDITS[self.mode][0] if self.mode in EDITS else int(self.mode[min(i, 3)])
    image = self.cameras[pitch].observe(scene, transform, min_height, min_fraction)
    return edit(image, *EDITS[self.mode]) if i == 0 and self.mode in EDITS else image


def shifted(world, axes):
  """Move cell boundaries only. Truncate the two outer cells at the image edges."""
  cam = lattice.camera(world, 2)
  for i, (name, rays) in enumerate((("x", "u"), ("y", "v"))):
    if axes[i]:
      size = getattr(cam, name)[-1]
      edges = np.r_[0, 1:size:2, size]
      setattr(cam, name, edges)
      setattr(cam, rays, ((edges[:-1]+edges[1:])*.5-world.p2[i, 2])/world.p2[i, i])
  return cam


def simulate(case, mode):
  if case.name != lattice.TARGET or mode not in MODES:
    raise ValueError("Unexpected intervention case")
  sensor = shifted(case.world, PHASES[mode]) if mode in PHASES else Switch(case.world, mode)
  world = replace(case.world, camera=sensor)
  trial = view_stream.run(world, view_replay.PROFILES["live40"], case.plant, case.delay)
  stream, (m, result, decisions) = trial
  if view_replay.horizon(m) != 6. or m["contact"] or m["gps_contact"]:
    raise ValueError("Expected full 6 s record before any pedestrian contact")
  chosen = next(d for d in decisions if d.line is not None)
  follow = view_replay.follower(case, mode, trial)
  scores = {k: v for k, v in follow.items() if k.startswith("d15_")}
  # In this case the fourth anonymous box is the rightmost one at capture 0.
  if stream.points[0].shape != (4, 5):
    raise ValueError("Unexpected first view")
  row = {"mode": mode, "x0_m": float(stream.points[0][-1, 2]), "capture": 279+view_stress.first_capture(trial),
         "line_m": chosen.line, "first_cmd": chosen.acceleration,
         **{k: m[k] for k in ("wait_s", "plan_s", "pcm_s", "decel_s", "peak_decel", "stop_s", "restarts", "gap_m", "gps_gap_m")},
         "a_min_2s": float(np.min(result.cols["a_true"][:201])),
         "time_under_neg25_s": float((result.cols["a_true"][:-1] < -2.5).sum())/100.,
         "at_stop_m": None if m["stop_s"] is None else float(np.interp(m["stop_s"], result.t, result.cols["x"])), **scores}
  return row


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--reports", required=True, type=Path)
  parser.add_argument("--out", required=True, type=Path)
  parser.add_argument("--jobs", type=int, choices=range(1, 5), default=2)
  args = parser.parse_args()
  if args.out.resolve() == args.reports.resolve():
    parser.error("Use a temporary output directory")
  args.out.mkdir(parents=True, exist_ok=True)
  case, = [c for c in view_replay.study(args.directory, args.reports) if c.name == lattice.TARGET]
  with ProcessPoolExecutor(args.jobs) as pool:
    rows = []
    for row in pool.map(simulate, [case]*len(MODES), MODES):
      rows.append(row)
      print(row["mode"], row["d15_contact_s"], flush=True)
  moving_trace.write(args.out/"lattice_swaps.csv", rows)


if __name__ == "__main__":
  main()
