"""Offline 50 km/h scooter sensitivity to horizontal field of view and latency.

Angles describe a synthetic center-point visibility test, not camera hardware.
Only the two camera parameters change. No vehicle settings are written.
"""
import argparse
import csv
from dataclasses import replace
from itertools import product
from pathlib import Path

from openpilot.tools.corolla_sil.junction import PLANTS
from openpilot.tools.corolla_sil.scooter import evaluate, scenes
from openpilot.tools.corolla_sil.yielding import Scene

FOV = (120, 130, 150)
DELAYS_MS = (150, 350)


def trials() -> list[tuple[Scene, str]]:
  cases = [s for s in scenes() if s.name in ("open", "hidden_3500") and s.truth and s.truth.actor.speed == 50. / 3.6]
  return [(replace(s, camera=replace(s.camera, fov_deg=angle, delay_ms=delay)), plant)
          for s, plant, angle, delay in product(cases, PLANTS, FOV, DELAYS_MS)]


def rows():
  # Sequential replay reuses one ignored control per plant via the existing cache.
  for scene, plant in trials():
    for row in evaluate(scene, plant):
      yield {"fov_deg": scene.camera.fov_deg, "delay_ms": scene.camera.delay_ms, **row}


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--csv", required=True, type=Path)
  args = parser.parse_args()
  with args.csv.open("w", newline="") as f:
    writer = None
    for row in rows():
      if writer is None:
        writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
        writer.writeheader()
      writer.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})
      f.flush()


if __name__ == "__main__":
  main()
