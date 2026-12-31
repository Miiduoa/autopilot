"""Does a longer prediction horizon address the 130-degree blind interval? Offline experiment only."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product
from pathlib import Path

from openpilot.tools.corolla_sil.junction import PLANTS
from openpilot.tools.corolla_sil.scooter import check_bounds, scenes
from openpilot.tools.corolla_sil.scooter_view import DELAYS_MS
from openpilot.tools.corolla_sil.yield_trials import check_straight, control, replay, score

HORIZONS = (4., 6.)
BASE = next(s for s in scenes() if s.name == "open" and s.truth and s.truth.actor.speed == 50. / 3.6)


def evaluate(plant: str, lost: bool, delay: int, horizon: float) -> list[dict]:
  camera = replace(BASE.camera, fov_deg=130., delay_ms=delay, blackout=(900, 30000) if lost else (0, 0))
  scene = replace(BASE, name="early_only" if lost else "open", camera=camera)
  assert scene.truth is not None
  check_bounds(scene.truth.actor)
  ref = control(scene.approach, plant)
  loop, result = replay(scene.approach, plant, camera, "predict", horizon=horizon)
  check_straight(float(loop.CP.steerActuatorDelay), result)
  # Same sensor configuration, including response-dependent visibility.
  # Compare a real crossing to a false detection in an otherwise empty scene.
  return [{"delay_ms": delay, "horizon_s": horizon, "phantom": case.truth is None,
           **score(case, plant, result, ref, loop)} for case in (scene, replace(scene, truth=None))]


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--csv", required=True, type=Path)
  parser.add_argument("--jobs", type=int, default=1)
  args = parser.parse_args()
  with ProcessPoolExecutor(args.jobs) as pool, args.csv.open("w", newline="") as f:
    writer = None
    tasks = product(PLANTS, (False, True), DELAYS_MS, HORIZONS)
    for rows in pool.map(evaluate, *zip(*tasks, strict=True)):
      for row in rows:
        if writer is None:
          writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
          writer.writeheader()
        writer.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})
      f.flush()


if __name__ == "__main__":
  main()
