"""Recompute anonymous peak forecasts, then retrospectively audit near-side motion and coverage."""
import argparse
from pathlib import Path

from openpilot.tools.corolla_sil import bound_report, kitti_labels, kitti_motion, moving_trace, parallax_edge_grid
from openpilot.tools.corolla_sil import parallax_reach as pr, parallax_reach_score as score, pixel_depth as pd, view_camera


def run(directory, cache, reports):
  windows = bound_report.read(reports/"parallax_side_windows.csv")
  direct = bound_report.read(reports/"parallax_side_entries.csv")
  labels = kitti_labels.load(directory)
  motions = kitti_motion.load(directory, labels)
  by_axis = {k: [] for k in pr.AXES}
  controls = []
  for key, seq in labels.items():
    motion = motions[key]
    shots = None
    if key in pd.LEFT:
      shots = list(pr.capture(parallax_edge_grid.load(cache, key)[0], motion.integrated))
      controls.extend(score.controls(key, view_camera.frames(directory, key, seq), shots, motion.speed))
    rows = pr.score_sequence(key, seq, motion, [r for r in windows if int(r["seq"]) == key], shots)
    for axis in pr.AXES:
      by_axis[axis].extend(rows[axis])
    print(key, len(rows["moving"]), flush=True)
  groups = list(zip(*by_axis.values(), strict=True))
  return {"positive": list(score.positives(groups)), "subject": list(score.by_subject(groups)),
          "speed": [r for k, data in by_axis.items() for r in score.profiles(k, data)],
          "continuous": [r for k, data in by_axis.items() for r in score.continuous(k, data)],
          "clock": [r for k in pr.AXES for r in score.clock(k, groups)],
          "cover": [r for k, data in by_axis.items() for r in score.coverage(k, data)],
          "entries": list(score.details(groups, direct)), "controls": controls}


def main():
  cli = argparse.ArgumentParser(description=__doc__)
  cli.add_argument("directory", type=Path)
  for name in ("cache", "reports", "out"):
    cli.add_argument("--"+name, type=Path, required=True)
  args = cli.parse_args()
  args.out.mkdir(parents=True, exist_ok=True)
  for name, rows in run(args.directory, args.cache, args.reports).items():
    moving_trace.write(args.out/f"parallax_reach_{name}.csv", rows)


if __name__ == "__main__":
  main()
