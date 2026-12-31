"""Counterfactual straight-approach conflicts during the initial red phase of junction.py.

No actor appears in perception. Intersect continuous time intervals for two
axis-aligned rectangles. Each time offset is a separate hypothetical crossing.
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np

from opendbc.car import DT_CTRL
from openpilot.tools.corolla_sil.junction import CASES, LINE, PLANTS, POLICIES, RADII, TURN, Case, at_station, inputs, replay
from openpilot.tools.corolla_sil.route_turns import VEHICLE_WIDTH
from openpilot.tools.corolla_sil.sim import CAR_LENGTH

CENTERS = tuple(i / 4 for i in range(8, 36))  # s when the actor passes the lane center
RED_END = 10.


@dataclass(frozen=True)
class Actor:
  name: str
  station: float  # center along ego x from initial bumper position
  width: float    # extent along ego x
  length: float   # extent along ego y
  speed: float    # lateral speed, m/s

  @property
  def half_time(self) -> float:
    return (VEHICLE_WIDTH + self.length) / (2. * self.speed)

  @property
  def bounds(self) -> tuple[float, float]:
    return self.station - self.width / 2., self.station + self.width / 2. + CAR_LENGTH


ACTORS = (Actor("person", LINE + 1.5, .60, .60, 1.2),
          Actor("car", LINE + 1.4, VEHICLE_WIDTH, CAR_LENGTH, 30. / 3.6))


def interval(t: np.ndarray, x: np.ndarray, actor: Actor) -> tuple[float, float] | None:
  """First and last observed instants with longitudinal overlap, including edge contact."""
  low, high = actor.bounds
  if high < x[0] or low > x[-1]:
    return None
  first, after = int(np.searchsorted(x, low)), int(np.searchsorted(x, high, side="right"))
  start = t[0] if first == 0 else np.interp(low, x[first-1:first+1], t[first-1:first+1])
  end = t[-1] if after == len(t) else np.interp(high, x[after-1:after+1], t[after-1:after+1])
  return float(start), float(end)


def encounter(t: np.ndarray, x: np.ndarray, v: np.ndarray, actor: Actor) -> dict:
  if t[0] > CENTERS[0] - actor.half_time or t[-1] < CENTERS[-1] + actor.half_time:
    raise ValueError("Incomplete crossing horizon")
  occupied = interval(t, x, actor)
  hits = []
  if occupied is not None:
    enter, leave = occupied
    for center in CENTERS:
      first = max(enter, center - actor.half_time)
      if first <= min(leave, center + actor.half_time) + 1e-10:
        hits.append((center, first, 3.6 * float(np.interp(first, t, v))))
  return {
    "actor": actor.name,
    "near_s": occupied[0] if occupied is not None else None,
    "last_overlap_s": occupied[1] if occupied is not None else None,
    "contacts": len(hits), "stationary_contacts": sum(kph == 0. for _, _, kph in hits),
    "first_center_s": hits[0][0] if hits else None, "last_center_s": hits[-1][0] if hits else None,
    "earliest_contact_s": hits[0][1] if hits else None,
    "min_ego_kph": min((hit[2] for hit in hits), default=None),
    "max_ego_kph": max((hit[2] for hit in hits), default=None),
  }


def evaluate(case: Case, direction: str, plant: str, policy: str) -> list[dict]:
  if case.green_at != RED_END:
    raise ValueError("Expected a red first phase")
  # Include the transition sample to interpolate the final red interval.
  loop, result = replay(inputs(case, direction), plant, policy, duration=RED_END + DT_CTRL)
  t, x, v = result.t, result.cols["x"], result.cols["v_true"]
  # Even the largest projection at zero lag must be on the initial straight
  # until the tail has cleared either conflict. Do not extrapolate to turns.
  lag = float(loop.CP.steerActuatorDelay)
  if max(a.bounds[1] for a in ACTORS) + lag * v.max() >= TURN:
    raise RuntimeError("Crossing would require rotating body geometry")
  crossing, kph = at_station(t, x, v, LINE)
  if crossing is not None and crossing >= RED_END:
    crossing = kph = None
  row = {"case": case.name, "intended": direction, "plant": plant, "policy": policy,
         "red_crossing_s": crossing, "red_crossing_kph": kph}
  return [{**row, **encounter(t, x, v, actor)} for actor in ACTORS]


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--csv", type=Path, required=True)
  parser.add_argument("--jobs", type=int, default=2)
  args = parser.parse_args()
  trials = product((c for c in CASES if c.green_at == RED_END), RADII, PLANTS, POLICIES)
  with ProcessPoolExecutor(args.jobs) as pool, args.csv.open("w", newline="") as f:
    writer = None
    for rows in pool.map(evaluate, *zip(*trials, strict=True)):
      for row in rows:
        if writer is None:
          writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
          writer.writeheader()
        writer.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})
      f.flush()


if __name__ == "__main__":
  main()
