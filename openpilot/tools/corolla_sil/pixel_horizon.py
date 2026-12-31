"""Extend the exact trajectory with five seconds of later recordings where they actually exist."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_report, moving_trace, pixel_replay as pr, view_camera, view_replay

RUNS = ("84", "96")
MODES = ("base", "one", "three")
FAULTS = ("unmarked", "common")


def identical(original, extended):
  (first, (_, a, before)), old = original
  (second, (_, b, after)), new = extended
  if (len(b.t)-len(a.t) != 500 or before != after[:len(before)] or old.added != new.added[:len(before)]
      or old.hits != new.hits[:len(before)] or first.world.camera.receipts != second.world.camera.receipts[:len(first.images)]):
    raise ValueError("Later recordings changed earlier decisions")
  for key in ("x", "v_true", "a_true", "a_target", "accel_cmd", "pcm_cmd", "acc_sent"):
    np.testing.assert_array_equal(a.cols[key], b.cols[key][:len(a.t)])


def study(case, longer, reports, out, original=pr.run):
  start = pr.score.starts([case], reports)[case.name]
  grids = pr.pixel_evidence.load(out, case.world.scene.key)
  prior = bound_report.read(out/"pixel_replay.csv")
  rows = []
  for fault in FAULTS:
    for mode in MODES:
      config = pr.SETTINGS[mode]
      short = original(case, start, fault, config, grids)
      extended = pr.run(longer, start, fault, config, grids)
      identical(short, extended)
      row, = [r for r in prior if (r["run"], r["mode"], r["fault"]) == (case.name, mode, fault)]
      metrics = []
      for scenario, (trial, gate) in zip((case, longer), (short, extended), strict=True):
        data = pr.score.score(scenario, start, fault, "monitor", trial, gate.states)
        keys = ("until_s", "launch_s", "travel_m", "contact_s", "contact_ids", "impact_kph", "gps_contact_s", "gps_contact_ids", "gps_impact_kph")
        metrics.append({k: data[k] for k in keys})
      moving_trace.verify(metrics[0], row)
      result = {"run": case.name, "fault": fault, "mode": mode, "prefix_s": len(short[1].hits)/20.-.05,
                **{"old_"+k: v for k, v in metrics[0].items()}, **metrics[1]}
      rows.append(result)
      print(case.name, fault, mode, result["contact_s"], result["gps_contact_s"], flush=True)
  return rows


def cases(directory, reports):
  lookup = {c.name: c for c in view_replay.study(directory, reports)}
  chosen = [lookup[n] for n in RUNS]
  windows = [(c.world.scene.key, c.world.scene.start, c.world.scene.end+50) for c in chosen]
  worlds = view_camera.worlds(directory, windows)
  return chosen, [replace(c, world=w) for c, w in zip(chosen, worlds, strict=True)]


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  if args.out.resolve() == args.reports.resolve():
    parser.error("Use temporary outputs")
  short, long = cases(args.directory, args.reports)
  with ProcessPoolExecutor(2) as pool:
    groups = pool.map(study, short, long, [args.reports]*len(short), [args.out]*len(short))
    moving_trace.write(args.out/"pixel_horizon.csv", [row for g in groups for row in g])


if __name__ == "__main__":
  main()
