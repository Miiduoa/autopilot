"""Offline range sensitivity on 19 additional sequences and 17 paired stress windows.

The threshold uses each detection's current recording-camera Z, even for
a fixed-origin stress test. Vary only the delayed schedule. The same frame,
vehicle, and full sequence of input depths share one simulation.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from openpilot.tools.corolla_sil import bound_report, moving_trace, near_depth, plane_other, plane_replay


def nested(before, after):
  """Check each delivered multiset, not just the total warning counts."""
  scene, (base, old, expanded), saved = before
  other, (orig, new, ext), row = after
  if ((scene.key, scene.start, scene.end, scene.speed) != (other.key, other.start, other.end, other.speed)
      or saved != row or base != orig or expanded != ext):
    raise ValueError("Unpaired comparison")
  plane_replay.count((old, new, expanded))


def design(directory: Path, reports: Path):
  """Rebuild the previous inputs before running the three camera-depth thresholds."""
  baseline, work = plane_other.cases(directory, reports)
  for row, prior in zip(baseline, bound_report.read(reports / "plane_capture.csv"), strict=True):
    moving_trace.verify(row, prior)
  # Identify each window and plant by its position in the verified control
  # table. Use the unrounded, per-frame schedule as part of the cache key.
  references, todo = {}, {}
  for i, (case, row) in enumerate(zip(work, bound_report.read(reports / "plane_stress.csv"), strict=True)):
    key = (i, case[1][1])
    references[key] = row
    todo[key] = case
  captures, order = [], []
  for limit in near_depth.LIMITS:
    predict = partial(near_depth.predict, limit=limit)
    rows, current = plane_other.cases(directory, reports, predict=predict)
    captures.extend({"limit_m": limit, **r} for r in rows)
    for i, (before, case) in enumerate(zip(work, current, strict=True)):
      nested(before, case)
      key = (i, case[1][1])
      todo.setdefault(key, case)
      order.append((limit, key))
    work = current
  return captures, references, order, todo


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--jobs", type=int, choices=range(1, 5), default=1)
  args = parser.parse_args()
  args.out.mkdir(exist_ok=True, parents=True)
  captures, references, order, todo = design(args.directory, args.reports)
  moving_trace.write(args.out / "near_capture.csv", captures)
  print(f"{len(order)} comparisons, {sum(k in references for _, k in order)} identical to plane,",
        f"{len(todo)-len(references)} distinct changes", flush=True)
  saved = {}
  with ProcessPoolExecutor(args.jobs) as pool:
    for i, (key, row) in enumerate(zip(todo, pool.map(plane_other.run, todo.values()), strict=True), 1):
      if key in references:
        moving_trace.verify(row, references[key])
      saved[key] = row
      print(i, row["seq"], row["start"], row["plant"], flush=True)
  moving_trace.write(args.out / "near_stress.csv", [{"limit_m": m, **saved[k]} for m, k in order])


if __name__ == "__main__":
  main()
