"""Exploratory sensitivity of the offline crossing gate to a longer velocity fit."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial
from itertools import product
from pathlib import Path

from openpilot.tools.corolla_sil.range_replay import PLANTS, evaluate, load

# Cases chosen to include the 0016-22 and 0016-26 counterexamples, not a test set.
CASES = ("0016-22-square", "0016-22-blend", "0016-22-faster", "0016-26-square", "0016-26-blend", "0016-26-faster",
         "0017-05-square", "0017-05-faster", "0016-13-faster", "0017-08-faster")


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("base", type=Path)
  parser.add_argument("faster", type=Path)
  parser.add_argument("--csv", type=Path, required=True)
  parser.add_argument("--jobs", type=int, default=2)
  parser.add_argument("--both", action="store_true", help="preserve a conflict detected by either speed estimate")
  args = parser.parse_args()
  method = "both" if args.both else "trend"
  traces = load(args.base) | load(args.faster)
  tasks = list(product(CASES, ("walker", "curb"), PLANTS))
  with ProcessPoolExecutor(args.jobs) as pool, args.csv.open("w", newline="") as f:
    writer = None
    work = ((scene, plant, traces[name]) for name, scene, plant in tasks)
    for (name, _, _), metrics in zip(tasks, pool.map(partial(evaluate, velocity=method), *zip(*work, strict=True)), strict=True):
      row = {"trace": name, "mode": method, **metrics}
      if writer is None:
        writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
        writer.writeheader()
      writer.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})
      f.flush()


if __name__ == "__main__":
  main()
