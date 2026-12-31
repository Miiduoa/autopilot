"""Stationary simulated hold with lateral approach warnings from recorded camera pairs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_report, moving_trace, parallax_grid as pg, parallax_motion as pm
from openpilot.tools.corolla_sil import pixel_depth as pd, pixel_horizon, pixel_replay as pr, view_replay, view_restart


@dataclass(frozen=True)
class Mode:
  horizon: float
  config: pr.Setting = pr.SETTINGS["one"]
  wide: bool = True


MODES = {
  "one": Mode(0., wide=False),
  "wide": Mode(0.),
  "short": Mode(1.),
  "approach": Mode(pm.HORIZON),
  "long": Mode(3.),
  "skew": Mode(pm.HORIZON, pr.SETTINGS["skew"]),
  "late": Mode(pm.HORIZON, pr.SETTINGS["late"]),
  "black": Mode(pm.HORIZON, pr.SETTINGS["black"]),
}
EXTEND = ("wide", "approach", "skew", "black")


def clouds(grid, pose, tracker, horizon):
  """Current surfaces and new predictions are additive. The latter cannot move the stop line."""
  i, j = np.nonzero(grid >= pd.MIN_AREA)
  points = np.column_stack((pg.X[i], np.full(len(i), .45), pd.Z[j]))
  current = (points @ pose[:3, :3].T + pose[:3, 3])[:, (0, 2)]
  observed = tracker.step(grid, pose)
  _, predicted = observed.entering(horizon)
  return current, predicted


def run(case, start, fault, mode, grids, *, omit=()):
  if fault not in pr.FAULTS:
    raise ValueError("Invalid fault")
  config = mode.config
  if omit and (not mode.wide or not mode.horizon or any(not case.world.scene.start <= k <= case.world.scene.end for k in omit)):
    raise ValueError("Cannot ablate absent prediction frames")
  if not mode.wide:
    return pr.run(case, start, fault, config, grids[:, :, pg.MIDDLE])
  cut = start+pr.con.DURATION
  world = case.world if fault != "clear" else pr.con.clear_world(case.world, cut)
  scene = world.scene
  data, tracker = [], pm.Tracker()
  for t, pose in enumerate(scene.poses):
    if (fault == "clear" and t >= cut) or (config.blackout and start <= t < cut):
      tracker = pm.Tracker()
      data.append(np.empty((0, 2)))
      continue
    frame = grids[config.lag, scene.start+t]
    current, projected = clouds(frame, pose, tracker, mode.horizon)
    data.append(current if scene.start+t in omit else np.vstack((current, projected)))
  return pr.simulate(case, start, fault, config, world, data)


def study(case, longer, reports, out):
  start = pr.score.starts([case], reports)[case.name]
  grids = pg.load(out, case.world.scene.key)
  saved = bound_report.read(reports/"pixel_replay.csv")
  rows, extension = [], []
  for fault in pr.FAULTS:
    base = run(case, start, fault, MODES["one"], grids)
    for name, mode in MODES.items():
      test = base if name == "one" else run(case, start, fault, mode, grids)
      trial, gate = test
      row, _ = pr.summarize(case, start, fault, name, reports, trial, gate, base[0])
      if name == "one":
        source, = [r for r in saved if (r["run"], r["mode"], r["fault"]) == (case.name, name, fault)]
        moving_trace.verify({k: v for k, v in row.items() if k not in ("shared_s", "changed_s")}, source)
      rows.append(row)
      print(case.name, fault, name, row["launch_s"], row["impact_kph"], row["gps_impact_kph"], flush=True)
      if longer is not None and name in EXTEND and fault != "clear":
        extended = run(longer, start, fault, mode, grids)
        pixel_horizon.identical(test, extended)
        metrics = pr.score.score(longer, start, fault, "monitor", extended[0], extended[1].states)
        keys = ("until_s", "launch_s", "travel_m", "contact_s", "impact_kph", "gps_contact_s", "gps_impact_kph", "occupied", "gps_occupied")
        extension.append({"run": case.name, "fault": fault, "mode": name, **{"old_"+k: row[k] for k in keys}, **{k: metrics[k] for k in keys}})
  return rows, extension


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--jobs", type=int, choices=range(1, 5), default=2)
  args = parser.parse_args()
  if args.reports.resolve() == args.out.resolve():
    parser.error("Use a separate directory for generated results")
  lookup = {c.name: c for c in view_replay.study(args.directory, args.reports)}
  extra = {c.name: c for c in pixel_horizon.cases(args.directory, args.reports)[1]}
  names = view_restart.STOPS
  with ProcessPoolExecutor(args.jobs) as pool:
    groups = pool.map(study, [lookup[n] for n in names], [extra.get(n) for n in names], [args.reports]*len(names), [args.out]*len(names))
    for tag, data in zip(("replay", "horizon"), zip(*groups, strict=True), strict=True):
      moving_trace.write(args.out/f"parallax_{tag}.csv", [r for rows in data for r in rows])


if __name__ == "__main__":
  main()
