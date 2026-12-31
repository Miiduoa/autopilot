"""SIL sensitivity to an additional delivery delay after pedestrian track projection.

The age of both camera feeds can be wrong while their relative alignment is
perfect. Shift reports, never the annotated people, vehicle or scoring clock.
"""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import moving_replay, moving_virtual
from openpilot.tools.corolla_sil.moving_gate import Schedule, Virtual

ADDED_FRAMES = (0, 1, 3)


def shift(rows: Schedule, delay: int) -> Schedule:
  if type(delay) is not int or not 0 <= delay < len(rows):
    raise ValueError("Invalid source-frame delay")
  return ((),) * delay + rows[:len(rows) - delay]


def delayed(plan: Virtual, delay: int) -> Virtual:
  """Deliver the same observations later with a fixed horizon. Never repeat a missing candidate."""
  reference = None if plan.reference is None else shift(plan.reference, delay)
  return replace(plan, depths=shift(plan.depths, delay), reference=reference)


def cases(directory: Path, cache: Path, selection: Path):
  for source in ("public", "square", "faster", "controls"):
    control = source == "controls"
    base = moving_virtual.cases(directory, cache, "public" if control else source, selection if control else None, restart=True)
    for scene, plan, plant, names in base:
      for d in ADDED_FRAMES:
        yield scene, delayed(plan, d), plant, [(name, f"{'control' if control else 'approach'}_plus_{d}", hold) for name, _, hold in names]


def evaluate(scene: moving_replay.Window, plan: Virtual, plant: str) -> dict:
  """Check all raw CAN validity samples, including the first half second before cruise engagement."""
  metrics, result, _ = moving_replay.execute(scene, plan, plant)
  return {**metrics, **startup(result.cols["can_valid"], result.cols["enabled"])}


def startup(valid: np.ndarray, enabled: np.ndarray) -> dict:
  if (valid.ndim != 1 or valid.shape != enabled.shape or not np.isin(valid, (0, 1)).all()
      or not np.isin(enabled, (0, 1)).all() or not enabled.any()):
    raise ValueError("Invalid CAN or engagement trace")
  missing = np.flatnonzero(valid == 0)
  first = int(np.flatnonzero(enabled)[0])
  if len(missing) and missing[-1] >= first:
    raise RuntimeError("CAN validity lost at or after engagement")
  return {"can_invalid_ticks": len(missing), "last_invalid_tick": int(missing[-1]) if len(missing) else None,
          "first_enabled_tick": first}


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--cache", type=Path, required=True)
  parser.add_argument("--selection", type=Path, required=True)
  parser.add_argument("--csv", type=Path, required=True)
  parser.add_argument("--jobs", type=int, default=3)
  args = parser.parse_args()
  if args.csv.suffix != ".csv" or args.csv.resolve() == args.selection.resolve() or args.jobs < 1:
    parser.error("Expected separate CSV output and positive worker count")
  moving_replay.run(list(cases(args.directory, args.cache, args.selection)), args.jobs, args.csv, evaluator=evaluate)


if __name__ == "__main__":
  main()
