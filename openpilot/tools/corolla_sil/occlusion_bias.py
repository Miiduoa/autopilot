"""Paired PC-only position-error stress test. No model inference or vehicle I/O.

Only the observations going into the original 150 ms queue change. Visibility,
true trajectories, contact scoring and the simulated control stack stay intact.
Offsets are synthetic stress levels, not measured errors or probabilities.
"""
import argparse
import csv
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from random import Random

import numpy as np

from openpilot.tools.corolla_sil.crossing import EDGE, PLANTS, RADIUS, START
from openpilot.tools.corolla_sil.occlusion import HORIZON, OcclusionLoop, Scene, Stream, Trial, scenes, score
from openpilot.tools.corolla_sil.sim import CAR_LENGTH, isolated_params

DELAY_MS = 150
EXTENDED_HORIZON = 18.
RHO = .95  # lag-one correlation at 20 Hz
SD_X, SD_Y = .50, .08  # stationary standard deviations, metres
DRIFT_SEED = 29


@dataclass(frozen=True)
class Bias:
  name: str
  dx: float = 0.  # positive means measured farther away
  dy: float = 0.  # positive means to the left (inward for these right-side approaches)
  drift_sign: int = 0


PROFILES = (
  Bias("exact"),
  Bias("near_2.5", dx=-2.5), Bias("far_2.5", dx=2.5),
  Bias("near_4", dx=-4.), Bias("far_4", dx=4.),
  Bias("outward", dy=-.25), Bias("inward", dy=.25),
  Bias("drift", drift_sign=1), Bias("mirror_drift", drift_sign=-1),
)


class BiasStream(Stream):
  def __init__(self, bias: Bias):
    super().__init__(DELAY_MS, "raw", None)
    self.bias = bias
    self.random = Random(DRIFT_SEED)
    self.dx = self.dy = 0.

  def update(self, ms: int, obs: tuple[float, float] | None) -> tuple[float, float] | None:
    # Paired opposite signs of one AR(1) trace. Draw on the capture clock
    # even while occluded, independently of observation content or response.
    b = self.bias
    if b.drift_sign:
      rho = RHO if ms else 0.  # start in the stationary distribution
      scale = b.drift_sign * math.sqrt(1. - rho**2)
      self.dx = rho * self.dx + scale * self.random.gauss(0., SD_X)
      self.dy = rho * self.dy + scale * self.random.gauss(0., SD_Y)
    if obs is not None:
      obs = (obs[0] + b.dx + self.dx, obs[1] + b.dy + self.dy)
    return super().update(ms, obs)


def study_scenes() -> list[Scene]:
  world = scenes()
  far = world["walk_far"]
  p = far.person
  # The identical walk ends 10 cm either side of the closed body boundary.
  def edge_stop(name: str, offset: float) -> Scene:
    return replace(far, person=replace(p, name=name, walk_for=(-EDGE + offset - p.y0) / p.vy))

  return [world["open"], far, edge_stop("edge_inside", .10), edge_stop("edge_curb", -.10)]


def trials(extended: bool = False) -> list[tuple[Trial, Bias]]:
  return [(Trial(scene, plant, DELAY_MS), bias) for scene in study_scenes() for plant in PLANTS for bias in PROFILES
          if not extended or bias.drift_sign or bias.name == "far_2.5"]


def movement(t: np.ndarray, front: np.ndarray, speed: np.ndarray, crossing_x: float, hit: float | None) -> dict:
  """Compare to the last sample of the original half-open 9 s window (8.99 s).

  A true standstill is zero velocity. A restart must exceed 0.05 m/s, the
  cutoff used for the endpoint gap. Stop all metrics at first contact.
  """
  cutoff = hit if hit is not None else t[-1]
  valid = (t >= 0.) & (t <= cutoff)
  stops = np.flatnonzero(valid & (speed == 0.))
  first = int(stops[0]) if stops.size else None
  restart = None
  if first is not None:
    moving = np.flatnonzero(valid & (t > t[first]) & (speed > .05))
    if moving.size:
      restart = float(t[moving[0]])

  prior = int(np.searchsorted(t, HORIZON)) - 1
  intact = hit is None or hit > t[prior]
  late = valid & (t >= HORIZON)
  advance = peak = None
  if late.any():
    advance = float(np.interp(cutoff, t, front) - front[prior])
    peak = 3.6 * float(max(speed[late].max(), np.interp(cutoff, t, speed)))
  return {
    "prior_end_kph": 3.6 * float(speed[prior]) if intact else None,
    "prior_stopped_gap_m": float(crossing_x - RADIUS - front[prior]) if intact and speed[prior] <= .05 else None,
    "first_stop_s": float(t[first]) if first is not None else None,
    "first_stop_gap_m": float(crossing_x - RADIUS - front[first]) if first is not None else None,
    "first_restart_s": restart, "late_advance_m": advance, "late_peak_kph": peak,
  }


def evaluate(trial: Trial, bias: Bias, *, extended: bool = False) -> dict:
  if trial.delay_ms != DELAY_MS or trial.method != "raw" or trial.seed is not None:
    raise ValueError("Expected the raw tracker with fixed 150 ms delivery and no additional noise")
  with isolated_params():
    loop = OcclusionLoop(trial)
    loop.stream = BiasStream(bias)
    if extended:
      # score() uses the full recorded trace for contact and the original
      # horizon for lateral occupancy. All study walks finish by t=3 s.
      if trial.scene.person.walk_for > HORIZON:
        raise ValueError("Extended study requires the pedestrian to stop by the original horizon")
      loop.sc.duration = START + EXTENDED_HORIZON
    result = loop.run()
  c = result.cols
  t = result.t - START
  if result.blocked_tx or result.can_invalid or result.safety_invalid or result.disengagements or loop.crossing_x is None:
    raise RuntimeError(f"Invalid simulation: {result.summary()}")
  if not np.all(c["enabled"][t >= 0.]) or not np.all((c["accel_cmd"] >= -3.5) & (c["accel_cmd"] <= 2.)):
    raise RuntimeError(f"Invalid controls: {trial} {bias}")

  row = score(trial, loop, result)
  if extended:
    row.update(movement(t, c["x"], c["v_true"], loop.crossing_x, row["contact_s"]))
  # Independent of observations. For noncontacts estimate closest rectangle
  # separation at 100 Hz. A swept contact takes precedence between samples.
  clearance = 0.
  if row["contact_s"] is None:
    x = loop.crossing_x - c["x"][t >= 0.]
    y = np.array([trial.scene.person.y(s) for s in t[t >= 0.]])
    longitudinal = np.maximum(0., np.maximum(x, -x - CAR_LENGTH) - RADIUS)
    clearance = float(np.hypot(longitudinal, np.maximum(0., np.abs(y) - EDGE)).min())
  return {"profile": bias.name, "bias_x_m": bias.dx, "bias_y_m": bias.dy, "drift_sign": bias.drift_sign,
          "drift_seed": DRIFT_SEED if bias.drift_sign else None, "clearance_100hz_m": clearance, **row}


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--csv", type=Path, required=True)
  parser.add_argument("--jobs", type=int, default=2)
  parser.add_argument("--extended", action="store_true", help="Replay the drift and +2.5 m profiles for 18 s after appearance")
  args = parser.parse_args()
  with ProcessPoolExecutor(args.jobs) as pool:
    rows = list(pool.map(partial(evaluate, extended=args.extended), *zip(*trials(args.extended), strict=True)))
  with args.csv.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
      writer.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})


if __name__ == "__main__":
  main()
