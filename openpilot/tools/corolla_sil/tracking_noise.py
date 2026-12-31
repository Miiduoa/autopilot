"""Synthetic track sensitivity study. No camera model, actuator output or vehicle interface.

For each seed both estimators see the same measurements. Noise is added to
observations alone. The contact scorer still has the original trajectory.
"""
import argparse
import csv
import math
import sys
from dataclasses import asdict
from itertools import pairwise
from random import Random

from openpilot.common.realtime import DT_MDL
from openpilot.tools.corolla_sil.crossing import PLANTS, START, Crossing, Track, cases, evaluate

SCENES = ("walk", "run", "side", "pause", "long_loss", "wait_at_curb", "turns_to_wait", "urban")
TRIALS = 100
NOISE_SD = .10  # m, assumed independent lateral jitter
DROP_RATE = .05  # assumed missing observations, in addition to scripted occlusion


class NoisyTrack(Track):
  def __init__(self, seed: int, fit: bool):
    super().__init__()
    self.fit = fit
    self.random = Random(seed)
    self.samples: list[tuple[float, float]] = []

  def velocity(self, now: float, y: float) -> float:
    if not self.fit:
      return super().velocity(now, y)
    # Fit y(t) using observed samples only. Short histories withhold motion
    # predictions, but an observed person already inside the path still counts.
    self.samples = [(t, p) for t, p in self.samples if round(now - t, 9) <= .4]
    self.samples.append((now, y))
    if len(self.samples) < 5:
      return 0.
    center = sum(t for t, _ in self.samples) / len(self.samples)
    return sum((t - center) * p for t, p in self.samples) / sum((t - center) ** 2 for t, _ in self.samples)

  def lead(self, now: float, observation: tuple[float, float] | None, mode: str) -> tuple[float, float] | None:
    # Consume both draws on every frame, even if the person is hidden.
    error = self.random.gauss(0., NOISE_SD)
    lost = self.random.random() < DROP_RATE
    if observation is not None:
      x, y = observation
      observation = None if lost else (x, y + error)
    return super().lead(now, observation, mode)


def trace(case: Crossing, seed: int, fit: bool) -> list[bool]:
  # Use a fixed comparison window, ending just before the bumper reaches
  # the person's longitudinal station at constant speed. This does not score contact.
  tracker = NoisyTrack(seed, fit)
  flags = []
  for i in range(math.ceil(case.gap * 3.6 / case.kph / DT_MDL)):
    t = round(i * DT_MDL, 9)
    obs = (case.gap, case.y(t)) if case.visible(t) else None
    flags.append(tracker.lead(t + START, obs, "retained") is not None)
  return flags


def study(case: Crossing, fit: bool) -> dict:
  first, transitions, active = [], 0, 0
  for seed in range(TRIALS):
    flags = trace(case, seed, fit)
    transitions += sum(a != b for a, b in pairwise(flags))
    active += sum(flags)
    if any(flags):
      first.append(flags.index(True) * DT_MDL)
  return {"name": case.name, "fit": fit, "trials": TRIALS, "ever_flagged": len(first),
          "mean_first_s": sum(first) / len(first) if first else None,
          "mean_transitions": transitions / TRIALS, "mean_flagged_s": active * DT_MDL / TRIALS}


def rows(closed_loop: bool):
  for case in cases():
    if case.name in SCENES:
      for fit in (False, True):
        if closed_loop:
          for plant in PLANTS:
            result = evaluate(case, plant, "retained", tracker=NoisyTrack(0, fit))
            yield {"fit": fit, "seed": 0, **asdict(result)}
        else:
          yield study(case, fit)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--closed-loop", action="store_true", help="run seed 0 on both virtual cars")
  args = parser.parse_args()
  for i, row in enumerate(rows(args.closed_loop)):
    if i == 0:
      writer = csv.DictWriter(sys.stdout, fieldnames=list(row), lineterminator="\n")
      writer.writeheader()
    writer.writerow({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()})
    sys.stdout.flush()


if __name__ == "__main__":
  main()
