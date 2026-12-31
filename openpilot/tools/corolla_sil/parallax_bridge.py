"""Probe when an approaching surface can still extend a valid stopped decision in clip 0019."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import kitti_labels, moving_trace, parallax_evidence, parallax_grid as pg
from openpilot.tools.corolla_sil import parallax_motion as pm, parallax_replay as replay, pixel_replay as pr, view_replay

RUNS = (("107", "unmarked"), ("104", "unmarked"), ("107", "clear"))
KEEPS = (20, 25, 30)
METHODS = ("wide", "approach", "long")


def timeline(case, sample, grids, people):
  """Reconstruct actual delivered inputs on the short-retention run. Labels used only for attribution."""
  trial, gate = sample
  stream, (m, result, _) = trial
  scene = case.world.scene
  tracker = pm.Tracker()
  data = []
  for t, pose in enumerate(scene.poses):
    time = (t+case.delay)/10.
    if time > view_replay.horizon(m):
      break
    frame = scene.start+t
    grid = grids[0, frame]
    all_tracks = tracker.step(grid, pose)
    if time < m["stop_s"]:
      continue
    tracks = all_tracks.local(pose)
    t10 = t+stream.delay
    distance = result.cols["x"][10*t10]
    surface = pr.seen(pr.points(grid[pg.MIDDLE], pose, True), distance, True)
    targets = people[people[:, 0] == frame]
    pairs = parallax_evidence.pair(tracks, targets)
    nearest = {i: int(targets[j, 1]) for j, i in pairs.items()}
    record = {}
    for h in (2, 3):
      ids, coords = all_tracks.entering(float(h))
      selected = [int(i) for i, point in zip(ids, coords, strict=True) if pr.seen(point[None], distance, True)]
      record[f"tracks{h}"] = "|".join(str(all_tracks.ids[i]) for i in selected)
      record[f"people{h}"] = "|".join(str(nearest.get(i, "-")) for i in selected)
    if gate.hits[2*t10] != bool(surface or record["tracks3"] or pr.seen(
        replay.clouds(grid, pose, pm.Tracker(), 0.)[0], distance, True)):
      raise ValueError("Unexplained receipt")
    person = next((i for i, pid in nearest.items() if pid == 83), None)
    data.append({"frame": frame, "received_s": time, "center": int(surface), "alert": int(gate.hits[2*t10]),
                 "retained": int(gate.added[2*t10]), "speed": float(result.cols["v_true"][10*t10]*3.6),
                 "id83": None if person is None else int(all_tracks.ids[person]),
                 "x83": None if person is None else float(all_tracks.xyz[person, 0]),
                 "vx83": None if person is None else float(all_tracks.velocity[person, 0]), **record})
  return data


def study(case, fault, directory, reports, out):
  start = pr.score.starts([case], reports)[case.name]
  grids = pg.load(out, case.world.scene.key)
  rows, trace = [], []
  if (case.name, fault) == RUNS[0]:
    sample = replay.run(case, start, fault, replay.MODES["long"], grids)
    trace = timeline(case, sample, grids, kitti_labels.load(directory)[19].people)
  for keep in KEEPS:
    base = replay.run(case, start, fault, replay.Mode(0., pr.Setting(keep)), grids)
    for name in METHODS:
      mode = replay.Mode(replay.MODES[name].horizon, pr.Setting(keep))
      test = base if name == "wide" else replay.run(case, start, fault, mode, grids)
      row, _ = pr.summarize(case, start, fault, name, reports, *test, base[0])
      gate = test[1]
      ticks = np.flatnonzero(gate.added) / 20.
      ticks = ticks[ticks <= row["until_s"]]
      row["last_hold_s"] = float(ticks[-1]) if len(ticks) else None
      rows.append({"keep_s": keep/10., **row})
      print(case.name, fault, keep, name, row["launch_s"], row["last_hold_s"], row["contact_s"], flush=True)
  return rows, trace


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--jobs", type=int, choices=range(1, 4), default=2)
  args = parser.parse_args()
  if args.reports.resolve() == args.out.resolve():
    parser.error("Use a temporary directory")
  lookup = {c.name: c for c in view_replay.study(args.directory, args.reports)}
  with ProcessPoolExecutor(args.jobs) as pool:
    groups = pool.map(study, [lookup[n] for n, _ in RUNS], [f for _, f in RUNS],
                      [args.directory]*len(RUNS), [args.reports]*len(RUNS), [args.out]*len(RUNS))
    for name, data in zip(("bridge", "timeline"), zip(*groups, strict=True), strict=True):
      moving_trace.write(args.out/f"parallax_{name}.csv", [r for rows in data for r in rows])


if __name__ == "__main__":
  main()
