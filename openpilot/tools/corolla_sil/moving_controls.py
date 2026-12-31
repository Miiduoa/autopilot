"""Post-hoc search for excessive braking on KITTI stretches with no known nearby conflict.

Select at most one six-second interval per sequence using the PUBLIC detector.
The same interval and starting state are used for each comparison. These are
stress cases, not a random sample or an assertion that braking is unnecessary.
"""
import argparse
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import kitti_band, kitti_labels, kitti_motion, kitti_regionlets
from openpilot.tools.corolla_sil.moving_eval import reference
from openpilot.tools.corolla_sil.moving_projection import anticipate, points, predictions
from openpilot.tools.corolla_sil.moving_replay import PLANTS, relative, run, schedule, window

LENGTH = 61


def select(motion: kitti_motion.Motion, band: kitti_band.Band, cross: np.ndarray, either: np.ndarray) -> dict:
  """Prioritize warning frames in [0.8, 5.0] s, break ties by 20 m count then earliest start."""
  if not cross.shape == either.shape == motion.speed.shape == band.people.shape or cross.dtype != bool or either.dtype != bool:
    raise ValueError("Expected aligned motion, labels and warning masks")
  eligible = []
  exclude = ~band.annotated | band.wider | band.near | (motion.posacc > 1.)
  for start in range(len(cross) - LENGTH + 1):
    end = start + LENGTH - 1
    if motion.speed[start] < .5 or exclude[start:end + 1].any():
      continue
    poses = relative(motion.integrated, start, end)
    heading = np.arctan2(poses[:, 0, 2], poses[:, 2, 2])
    if np.abs(poses[:, 0, 3]).max() > 2. or np.rad2deg(np.abs(heading)).max() > 5.:
      continue
    interval = slice(start + 8, start + 51)
    eligible.append((int(cross[interval].sum()), int(either[interval].sum()), -start))
  count, shorter, index = max(eligible, default=(0, 0, 0))
  return {"eligible": len(eligible), "cross_frames": count, "either_frames": shorter, "start": -index if count else None}


def cases(directory: Path):
  data = kitti_labels.load(directory)
  bands = kitti_band.load(directory)
  motion = kitti_motion.load(directory, keys=range(21))
  raw = kitti_regionlets.load(directory)
  audit, tasks = [], []
  for key, seq in data.items():
    rows = points(seq.p2, reference(seq, raw[key]))
    output = predictions(rows, motion[key])
    methods = {p.method: p for p in output + anticipate(output)}

    flags = {name: np.bincount(pred.frame[pred.selected], minlength=seq.frames) > 0
             for name, pred in methods.items() if name in ("cross", "either")}
    choice = select(motion[key], bands[key], flags["cross"], flags["either"])
    start = choice["start"]
    # Audit hazards inside the longer horizon without changing which controls were selected.
    distant = bands[key].distant[start:start + LENGTH] if start is not None else None
    audit.append({"seq": key, **choice, "distant_people": int(distant[:, 0].sum()) if distant is not None else None,
                  "distant_other": int(distant[:, 1:].any(axis=1).sum()) if distant is not None else None})
    if start is None:
      continue
    scene = window(key, start, start + LENGTH - 1, seq.people, motion[key])
    groups = defaultdict(list)
    groups[((),) * LENGTH].append(("blind", "none", 0))
    for name, hold in (("either", 0), ("cross", 0), ("cross", 3)):
      lines = schedule(start, scene.poses, rows, methods[name], hold)
      groups[lines].append(("regionlets", name, hold))
    for lines, names in groups.items():
      for plant in PLANTS:
        tasks.append((scene, lines, plant, names))
  return audit, tasks


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--jobs", type=int, default=2)
  args = parser.parse_args()
  audit, tasks = cases(args.directory)
  args.out.mkdir(parents=True, exist_ok=True)
  with (args.out / "moving_selection.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(audit[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(audit)
  run(tasks, args.jobs, args.out / "moving_controls.csv")


if __name__ == "__main__":
  main()
