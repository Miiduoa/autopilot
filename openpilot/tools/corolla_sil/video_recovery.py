"""Paired follow-up on two equal-coverage masks. No new images or vehicle interfaces."""
import argparse
import csv
from dataclasses import replace
from itertools import product
from pathlib import Path

from openpilot.tools.corolla_sil.group_trials import summarize
from openpilot.tools.corolla_sil.group_yield import replay
from openpilot.tools.corolla_sil.junction import PLANTS
from openpilot.tools.corolla_sil.video_masks import SAMPLES, scenario, schedules


def windows(archive: Path, cache: Path) -> dict[int, tuple[bool, ...]]:
  masks = schedules(archive, cache, "public")
  result = {w: mask for mask, pairs in masks.items() for policy, w in pairs if policy == "greedy" and w in (8, 10)}
  if set(result) != {8, 10} or any(sum(mask) != SAMPLES - 7 for mask in result.values()):
    raise RuntimeError("Expected two schedules with seven missing samples each")
  return result


def compare(mask: tuple[bool, ...], plant: str, method: str) -> list[dict]:
  single = scenario("one", mask)
  loop, result = replay(plant, single.cameras, method)
  # Counterexample: a merged detection is indistinguishable from the
  # departing pedestrian, while a second unseen person stops in the lane.
  # Their paths are 1 m apart, so their physical boxes do not intersect.
  a = single.truth[0]
  b = replace(a, actor=replace(a.actor, station=a.actor.station - 1.), stop=0.)
  hidden = replace(single, name="unseen_parallel", truth=(a, b))
  return [summarize(trial, plant, method, loop.events, result) for trial in (single, hidden)]


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("archive", type=Path)
  parser.add_argument("cache", type=Path)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  masks = windows(args.archive, args.cache)
  with args.csv.open("w", newline="") as f:
    writer = None
    for n, plant, method in product(sorted(masks), PLANTS, ("projected", "refit")):
      for result in compare(masks[n], plant, method):
        row = {"window": n, **result}
        if writer is None:
          writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
          writer.writeheader()
        writer.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})
      f.flush()


if __name__ == "__main__":
  main()
