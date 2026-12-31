"""Retrospective timing sensitivity on the selected 0019 crossing. No identity-based intervention."""
import argparse
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_report, moving_trace, parallax_grid as pg, parallax_replay as replay
from openpilot.tools.corolla_sil import pixel_replay as pr, view_replay

LOSS = {"all": (), "first": tuple(range(1009, 1016)), "last": (1032,), "both": (*range(1009, 1016), 1032)}


def study(case, reports, out):
  start = pr.score.starts([case], reports)[case.name]
  grids = pg.load(out, case.world.scene.key)
  known = bound_report.read(out/"parallax_bridge.csv")
  rows = []
  for keep in (20, 25):
    mode = replay.Mode(3., pr.Setting(keep))
    baseline = replay.run(case, start, "unmarked", mode, grids)
    ref, = [r for r in known if r["run"] == case.name and r["mode"] == "long" and r["fault"] == "unmarked" and float(r["keep_s"]) == keep/10.]
    for loss, omit in LOSS.items():
      trial, gate = baseline if not omit else replay.run(case, start, "unmarked", mode, grids, omit=omit)
      row, _ = pr.summarize(case, start, "unmarked", "long", reports, trial, gate, baseline[0])
      if not omit:
        moving_trace.verify({k: v for k, v in row.items() if k not in ("changed_s", "shared_s")}, ref)
      else:
        for t in range(len(gate.data)):
          capture = case.world.scene.start+t
          # Suppress predicted edge points only. There is no change to history or later observations.
          expected = baseline[1].data[t]
          if capture in omit:
            if len(expected) <= len(gate.data[t]):
              raise ValueError("No prediction removed")
            expected = expected[:len(gate.data[t])]
          if not np.array_equal(expected, gate.data[t]):
            raise ValueError("Additional input changed")
      rows.append({"keep_s": keep/10., "omit": loss, **row})
      print(keep, loss, row["changed_s"], row["launch_s"], row["travel_m"], flush=True)
  return rows


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  if args.reports.resolve() == args.out.resolve():
    parser.error("Use a separate output directory")
  case, = [c for c in view_replay.study(args.directory, args.reports) if c.name == "107"]
  moving_trace.write(args.out/"parallax_loss.csv", study(case, args.reports, args.out))


if __name__ == "__main__":
  main()
