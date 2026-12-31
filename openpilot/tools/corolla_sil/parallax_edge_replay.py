"""Desktop-only paired crop replay for case 107, with first-touch truncation."""
import argparse
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_report, camera_stereo, kitti_labels, moving_trace, parallax_bridge as bridge
from openpilot.tools.corolla_sil import parallax_edge, parallax_edge_grid as edge, parallax_grid as pg
from openpilot.tools.corolla_sil import parallax_replay as replay, pixel_replay as pr, view_replay


def study(directory, reports, prior, cache):
  case, = [c for c in view_replay.study(directory, reports) if c.name == "107"]
  start = pr.score.starts([case], reports)[case.name]
  people = kitti_labels.load(directory)[19].people
  cameras = camera_stereo.projections(directory/"data_tracking_calib.zip", 19)
  reference = {(r["fault"], r["mode"]): r for r in bound_report.read(reports/"parallax_replay.csv") if r["run"] == case.name}
  control = {}
  data, timeline = [], []
  for crop, grids in zip(parallax_edge.EDGES, (pg.load(prior, 19), edge.load(cache, 19)), strict=True):
    for fault in ("unmarked", "clear"):
      base = None
      for name in ("one", "wide", "long"):
        test = replay.run(case, start, fault, replay.MODES[name], grids)
        trial, gate = test
        if base is None:
          base = trial
        row, _ = pr.summarize(case, start, fault, name, reports, trial, gate, base)
        if crop == parallax_edge.EDGES[0]:
          moving_trace.verify(row, reference[fault, name])
          control[fault, name] = trial
        comparison, _ = pr.summarize(case, start, fault, name, reports, trial, gate, control[fault, name])
        active = np.flatnonzero(gate.added)/20.
        active = active[active <= row["until_s"]]
        data.append({"edge": crop, **row, "prior_changed_s": comparison["changed_s"], "prior_shared_s": comparison["shared_s"],
                     "last_hold_s": float(active[-1]) if len(active) else None})
        print(crop, fault, name, row["launch_s"], row["contact_s"], data[-1]["last_hold_s"], flush=True)
        if fault == "unmarked" and name == "long":
          trace = bridge.timeline(case, test, grids, people)
          if crop == parallax_edge.EDGES[0]:
            for r, old in zip(trace, bound_report.read(reports/"parallax_timeline.csv"), strict=True):
              moving_trace.verify(r, old)
          tag = "old" if crop == parallax_edge.EDGES[0] else "new"
          for r in trace:
            truth = people[(people[:, 0] == r["frame"]) & (people[:, 1] == 83)]
            e = parallax_edge.exposure(truth[0], cameras) if len(truth) else {}
            timeline.append({"edge": crop, **r, "fraction": e.get(tag+"_fraction"), "both_x": e.get(tag+"_both_x")})
  return data, timeline


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  for name in ("reports", "prior", "cache", "out"):
    parser.add_argument("--"+name, type=Path, required=True)
  args = parser.parse_args()
  args.out.mkdir(exist_ok=True, parents=True)
  for name, rows in zip(("replay", "timeline"), study(args.directory, args.reports, args.prior, args.cache), strict=True):
    moving_trace.write(args.out/f"parallax_edge_{name}.csv", rows)


if __name__ == "__main__":
  main()
