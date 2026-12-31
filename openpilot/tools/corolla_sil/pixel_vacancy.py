"""Sensitivity to non-pedestrian surface warnings while resuming from a stop.

A measured sequence with no overlapping 3D object labels is transplanted
as flags, without using the donor's camera poses or claiming road clearance.
"""
import argparse
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import kitti_labels, moving_trace, pixel_evidence as pe, pixel_replay as pr, view_camera, view_replay

DONORS = {"island": (6, 231, 247), "junction": (19, 990, 1014)}
HOLDS = (0, 10, 30)


def controls(n, pulses):
  if n < max(map(len, pulses.values())) or any(np.asarray(p).dtype != np.bool_ for p in pulses.values()):
    raise ValueError("Expected complete boolean pulse trains")
  blank = np.zeros(n, dtype=bool)
  return {"vacant": blank, **{k: np.pad(values, (0, n-len(values))) for k, values in pulses.items()},
          "stuck": np.ones(n, dtype=bool)}


def schedules(directory, out):
  seqs = kitti_labels.load(directory)
  signals = {}
  for name, (key, first, last) in DONORS.items():
    groups = view_camera.frames(directory, key, seqs[key])
    if any(pe.nearby(group) for group in groups[first:last+1]):
      raise ValueError("Expected no overlapping labelled object")
    grids = pe.load(out, key)[0, first:last+1]
    signals[name] = grids.max(axis=(1, 2)) >= pr.pd.MIN_AREA
    if not signals[name].all():
      raise ValueError("Unexpected break in the selected warning episode")
  return signals


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  if args.out.resolve() == args.reports.resolve():
    parser.error("Please use a separate output directory")
  case, = [c for c in view_replay.study(args.directory, args.reports) if c.name == "107"]
  start = pr.score.starts([case], args.reports)[case.name]
  cut = start+pr.con.DURATION
  grids = pe.load(args.out, case.world.scene.key)
  baseline, gate = pr.run(case, start, "clear", pr.SETTINGS["base"], grids)
  ref, _ = pr.summarize(case, start, "clear", "base", args.reports, baseline, gate, baseline)
  rows = []
  for name, signal in controls(len(case.world.actors)-cut, schedules(args.directory, args.out)).items():
    # Raw mode passes a bit only. Any point in the corridor produces exactly that signal.
    data = [np.array([[0., 10.]]) if bit else np.empty((0, 2)) for bit in signal]
    for keep in HOLDS:
      trial, gate = pr.run(case, start, "clear", pr.Setting(keep, mapped=False), grids, substitute=data)
      report, _ = pr.summarize(case, start, "clear", name, args.reports, trial, gate, baseline)
      received = signal[:len(signal)-case.delay]
      if not np.array_equal(gate.hits[2*(cut+case.delay)::2], received):
        raise ValueError("Substituted delivery clock differs")
      if report["contact_s"] or report["gps_contact_s"]:
        raise ValueError("Unexpected contact after synthetic removal")
      launch = report["launch_s"]
      row = {"source": name, "keep_s": keep/10., "warning_frames": int(received.sum()), "baseline_s": ref["launch_s"],
             "launch_s": launch, "delta_s": None if launch is None else launch-ref["launch_s"],
             **{k: report[k] for k in ("added", "first_hold_s", "until_s", "move_s", "travel_m")}}
      rows.append(row)
      print(name, keep, launch, flush=True)
  moving_trace.write(args.out/"pixel_vacancy.csv", rows)


if __name__ == "__main__":
  main()
