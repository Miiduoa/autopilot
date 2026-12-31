"""Re-evaluate lateral crossing warnings relative to the simulated path, desktop only."""
import argparse
import csv
from pathlib import Path

from openpilot.tools.corolla_sil import kitti_labels, kitti_motion, kitti_moving, kitti_regionlets
from openpilot.tools.corolla_sil.moving_controls import LENGTH
from openpilot.tools.corolla_sil.moving_eval import reference
from openpilot.tools.corolla_sil.moving_gate import Virtual, swept_depths
from openpilot.tools.corolla_sil.moving_projection import anticipate, points, predictions
from openpilot.tools.corolla_sil.moving_replay import PLANTS, WINDOWS, run, schedule, window


def controls(path: Path) -> tuple[tuple[int, int, int], ...]:
  """Reuse the preselected Regionlets stress clips without ranking them again."""
  with path.open(encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f))
  if sorted(int(r["seq"]) for r in rows) != list(range(21)):
    raise ValueError("Expected one selection row per training sequence")
  windows = []
  for row in rows:
    if bool(row["start"]) != (int(row["cross_frames"]) > 0):
      raise ValueError("Inconsistent control selection")
    if row["start"]:
      start = int(row["start"])
      windows.append((int(row["seq"]), start, start + LENGTH - 1))
  if len(windows) != 8:
    raise ValueError("Missing control windows")
  return tuple(windows)


def cases(directory: Path, cache: Path | None, source: str, selection: Path | None, *, restart=False, margins=False):
  if margins and restart:
    raise ValueError("Margin and stationary extension experiments are separate")
  if selection is not None and source != "public":
    raise ValueError("Control clips require public detections")
  windows = WINDOWS if selection is None else controls(selection)
  data = kitti_labels.load(directory)
  motion = kitti_motion.load(directory, keys=sorted({key for key, _, _ in windows}))
  raw = kitti_regionlets.load(directory) if source == "public" else {}
  for key, poses in motion.items():
    seq = data[key]
    arms = {}
    if source == "public":
      if selection is None:
        annotated = seq.people[:, [0, 1, 6, 7, 8]].copy()
        annotated[:, 1] += 1
        arms["labels"] = annotated
      arms["regionlets"] = points(seq.p2, reference(seq, raw[key]))
    else:
      if cache is None:
        raise ValueError("Expected full image caches")
      arms[source] = points(seq.p2, kitti_moving.track(cache, key, source))
    for name, captures in arms.items():
      cross = next(p for p in anticipate(predictions(captures, poses)) if p.method == "cross")
      for k, start, end in windows:
        if k != key:
          continue
        scene = window(key, start, end, seq.people, poses)
        baseline = schedule(start, scene.poses, captures, cross, 3)
        if margins:
          # Screening sensitivity only. Neither the contact oracle nor the hold changes.
          for cm in (150, 180):
            widened = swept_depths(captures, poses, start, end, half_width=cm / 100.)
            for plant in PLANTS:
              yield scene, Virtual(widened, False, reference=baseline), plant, [(name, f"width_{cm}", 3)]
          continue
        depths = swept_depths(captures, poses, start, end)
        for method in (("restart",) if restart else ("recenter", "combine")):
          plan = Virtual(depths, combine=method == "combine", reference=baseline, stopped_hold=12 if restart else None)
          for plant in PLANTS:
            yield scene, plan, plant, [(name, method, plan.stopped_hold if restart else plan.hold)]


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--source", choices=("public", "square", "faster"), default="public")
  parser.add_argument("--cache", type=Path)
  parser.add_argument("--selection", type=Path, help="Use moving_selection.csv instead of the six approaches")
  parser.add_argument("--jobs", type=int, default=2)
  mode = parser.add_mutually_exclusive_group()
  mode.add_argument("--margins", action="store_true", help="Test 1.50 and 1.80 m half-width around the virtual path")
  mode.add_argument("--restart", action="store_true", help="Extend retention only at simulated standstill")
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  tasks = list(cases(args.directory, args.cache, args.source, args.selection, restart=args.restart, margins=args.margins))
  run(tasks, args.jobs, args.csv)


if __name__ == "__main__":
  main()
