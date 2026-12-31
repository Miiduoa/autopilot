"""Desktop-only single-scooter crossing on the synthetic green right-turn approach.

Compare unchanged no-track motion against the existing delayed observation
gate. The scooter travels straight at fixed lateral speed. There is no
image detector, rider response, physical PCS braking or vehicle connection.
"""
import argparse
import csv
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np

from openpilot.common.hardware import PC
from openpilot.tools.corolla_sil.junction import PLANTS
from openpilot.tools.corolla_sil.junction_conflicts import ACTORS, Actor, interval
from openpilot.tools.corolla_sil.yield_trials import check_straight, control, replay, score
from openpilot.tools.corolla_sil.yielding import Camera, Motion, Scene

SPEEDS = (20, 35, 50)
CENTER = 5.75  # s from approach start


def scenes() -> list[Scene]:
  cases = []
  for kph in SPEEDS:
    motion = Motion(Actor("scooter", 37.5, .75, 2., kph / 3.6), CENTER)
    clear = Camera(motion)
    for name, camera in (("open", clear), ("van", replace(clear, van=True)),
                         ("hidden_3500", replace(clear, blackout=(0, 3500))),
                         ("hidden_5000", replace(clear, blackout=(0, 5000)))):
      cases.append(Scene(name, "green", motion, camera))
  return cases


def check_bounds(actor: Actor) -> None:
  # control() and check_straight() include preview travel beyond the largest
  # built-in crossing. Only reuse that bound if it covers the entire scooter.
  low, high = actor.bounds
  if not 0. <= low < high <= max(a.bounds[1] for a in ACTORS):
    raise ValueError("Scooter footprint outside validated straight approach")


def evaluate(scene: Scene, plant: str) -> list[dict]:
  if not PC:
    raise RuntimeError("Desktop simulation only")
  motion = scene.truth
  if motion is None or motion.stop is not None:
    raise ValueError("Expected a continuous lateral crossing")
  actor = motion.actor
  check_bounds(actor)
  reference = control(scene.approach, plant)
  loop, result = replay(scene.approach, plant, scene.camera, "predict")
  check_straight(float(loop.CP.steerActuatorDelay), result)
  if not loop.changed:
    for field in ("x", "v_true", "a_true", "pcm_cmd", "acc_sent", "should_stop"):
      np.testing.assert_array_equal(result.cols[field], reference.cols[field])

  # Truth is only used for scoring. Time separation is defined only for
  # completed noncontact passages of both rectangles through the conflict.
  enters, leaves = motion.center - actor.half_time, motion.center + actor.half_time
  rows = []
  for trace, gate in ((reference, None), (result, loop)):
    row = score(scene, plant, trace, reference, gate)
    separation = None
    if row["contact_s"] is None and row["cleared_zone"]:
      span = interval(trace.t, trace.cols["x"], actor)
      assert span is not None
      separation = max(span[0] - leaves, enters - span[1])
      if separation <= 0.:
        raise RuntimeError("Unexpected overlap in a contact-free trial")
    rows.append({"scooter_kph": actor.speed * 3.6, "enters_s": enters, "leaves_s": leaves,
                 "separation_s": separation, **row})
  return rows


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--csv", required=True, type=Path)
  args = parser.parse_args()
  # One process. The no-track reference is cached once per plant.
  with args.csv.open("w", newline="") as f:
    writer = None
    for scene, plant in product(scenes(), PLANTS):
      for row in evaluate(scene, plant):
        if writer is None:
          writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
          writer.writeheader()
        writer.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})
      f.flush()


if __name__ == "__main__":
  main()
