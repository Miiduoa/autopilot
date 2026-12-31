"""Offline crossing benchmark. No image detector, stock PCS intervention or real vehicle I/O.

Compare three hypothetical ways a lateral track might become a model lead. All use the
same observations and the existing SIL stack. Score contact separately against ground
truth, including contact with the side of the car after the front has passed.
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from openpilot.common.hardware import PC
from openpilot.tools.corolla_sil.plant import NOMINAL, PESSIMISTIC
from openpilot.tools.corolla_sil.sim import CAR_LENGTH, ClosedLoop, Scenario, Target, isolated_params

START = 3.0  # seconds of free driving before the pedestrian appears
HALF_WIDTH = 1.78 / 2  # virtual car, m, excluding mirrors
RADIUS = 0.30  # pedestrian represented by a 0.6 m square
EDGE = HALF_WIDTH + RADIUS
CONTACT_EPS_M = 1e-9  # floating point comparisons at a closed body boundary, not a safety margin
MODES = ("in_path", "projected", "retained")
PLANTS = {"nominal": NOMINAL, "slow": PESSIMISTIC}


@dataclass(frozen=True)
class Crossing:
  name: str
  kph: int
  gap: float  # from front bumper to pedestrian center at START
  y0: float = -3.6  # m, right of path
  vy: float = 1.2  # m/s leftward
  walk_for: float = 6.0  # s before stopping
  visible_after: float = 0.3  # s after START, includes occlusion and initial detection latency
  dropout: tuple[float, float] | None = None  # half-open interval of missing observations
  missed: bool = False

  def y(self, elapsed: float) -> float:
    return self.y0 + self.vy * min(elapsed, self.walk_for)

  def visible(self, elapsed: float) -> bool:
    return (not self.missed and elapsed >= self.visible_after and
            (self.dropout is None or not self.dropout[0] <= elapsed < self.dropout[1]))


def cases() -> list[Crossing]:
  walk = Crossing("walk", 30, 25.)
  stop = replace(walk, name="pause", walk_for=3.)
  return [
    walk, replace(walk, name="from_left", y0=3.6, vy=-1.2),
    replace(walk, name="run", y0=-6., vy=3., gap=17.),
    replace(walk, name="side", gap=15.),
    replace(walk, name="already_clear", gap=50.),
    replace(walk, name="wait_at_curb", vy=0.),
    replace(walk, name="turns_to_wait", walk_for=1.5),
    stop, replace(stop, name="late", visible_after=2.3),
    replace(stop, name="miss", missed=True),
    replace(stop, name="brief_loss", dropout=(1.8, 2.3)),
    replace(stop, name="long_loss", dropout=(1.5, 4.5)),
    replace(walk, name="curb_loss", walk_for=1.5, dropout=(1.5, 4.5)),
    replace(stop, name="close", kph=50, gap=12., y0=-1., vy=1., walk_for=1.),
    replace(stop, name="urban", kph=50, gap=45.),
    replace(stop, name="urban_late", kph=50, gap=45., visible_after=1.8),
    replace(stop, name="urban_far", kph=50, gap=60.),
  ]


@dataclass
class Track:
  """Only observations up to now. No access to the crossing script or future poses."""
  last: tuple[float, float, float] | None = None  # timestamp, stationary road coordinate, lateral offset
  vy: float = 0.
  conflict: bool = False

  def velocity(self, now: float, y: float) -> float:
    if self.last is not None and 0 < round(now - self.last[0], 9) <= 0.6:
      return (y - self.last[2]) / (now - self.last[0])
    return 0.

  def lead(self, now: float, observation: tuple[float, float] | None, mode: str) -> tuple[float, float] | None:
    if mode not in MODES:
      raise ValueError(mode)
    if observation is not None:
      x, y = observation
      self.vy = self.velocity(now, y)
      self.last = now, x, y
    if self.last is None:
      return None
    t, x, y = self.last
    age = round(now - t, 9)
    # Retain a possible conflict for a finite outage. This can brake unnecessarily
    # when a person stops at the curb just as the detector loses them.
    if mode == "retained" and self.conflict and 0. < age <= 3.:
      return x, y
    if age > (0. if mode == "in_path" else 0.6):
      return None
    y += age * self.vy
    # A constant-velocity projection can be wrong, e.g. someone stops at the curb.
    end = y + (0. if mode == "in_path" else 2.5) * self.vy
    overlaps = min(y, end) <= EDGE and max(y, end) >= -EDGE
    if observation is not None:
      self.conflict = overlaps
    return (x, y) if overlaps else None


class CrossingLoop(ClosedLoop):
  def __init__(self, case: Crossing, plant: str, mode: str):
    if not PC:
      raise RuntimeError("Desktop simulation only")
    super().__init__(Scenario(case.name, START + 12., v0=case.kph / 3.6, set_speed_kph=case.kph), plant=PLANTS[plant])
    self.case = case
    self.mode = mode
    self.crossing_x: float | None = None
    self.track = Track()
    self.person = Target(radar=False, vision_prob=0.9, vision_delay=0., vision_range=60.)

  def _perceive(self, t: float, v_ego: float, a_ego: float, states: list):
    elapsed = round(t - START, 9)
    if elapsed >= 0.:
      ego = self.car.plant.x
      if self.crossing_x is None:
        self.crossing_x = ego + self.case.gap
      obs = (self.crossing_x, self.case.y(elapsed)) if self.case.visible(elapsed) and 0. < self.crossing_x - ego <= 60. else None
      lead = self.track.lead(t, obs, self.mode)
      if lead is not None:
        x, self.person.y = lead
        states = [(self.person, x - ego, 0.)]
    return super()._perceive(t, v_ego, a_ego, states)


def contact_time(case: Crossing, t: np.ndarray, front: np.ndarray, crossing_x: float) -> float | None:
  """Intersect the lateral occupancy interval with the car's swept length. t is relative to START.
  The car moves forwards, the pedestrian moves at constant lateral speed then stops.
  Interpolate between 100 Hz car positions. Touching an edge counts as contact.
  """
  start, end = max(0., float(t[0])), float(t[-1])
  if start > end:
    return None
  # The lateral trajectory is monotone, then constant. Compare positions at
  # both endpoints so a stop exactly on either closed edge remains occupied.
  left, right = case.y(start), case.y(end)
  if min(left, right) > EDGE + CONTACT_EPS_M or max(left, right) < -EDGE - CONTACT_EPS_M:
    return None
  if case.vy != 0.:
    enter, leave = sorted((edge - case.y0) / case.vy for edge in (-EDGE, EDGE))
    if abs(left) > EDGE + CONTACT_EPS_M:
      start = min(enter, end, case.walk_for)
    if abs(right) > EDGE + CONTACT_EPS_M:
      end = max(start, leave)
  if np.interp(start, t, front) > crossing_x + CAR_LENGTH + RADIUS + CONTACT_EPS_M:
    return None
  threshold = crossing_x - RADIUS
  if np.interp(end, t, front) < threshold - CONTACT_EPS_M:
    return None
  i = int(np.searchsorted(front, threshold - CONTACT_EPS_M))
  entry = float(np.interp(threshold, front[i-1:i+1], t[i-1:i+1])) if i else float(t[0])
  return min(end, max(start, entry))


@dataclass(frozen=True)
class Outcome:
  name: str
  plant: str
  mode: str
  kph: int
  gap_m: float
  first_lead_s: float | None
  contact_s: float | None
  impact_kph: float | None
  peak_decel: float
  end_kph: float | None


def evaluate(case: Crossing, plant: str, mode: str, *, tracker: Track | None = None) -> Outcome:
  with isolated_params():
    loop = CrossingLoop(case, plant, mode)
    if tracker is not None:
      loop.track = tracker
    r = loop.run()
  if r.blocked_tx or r.can_invalid or r.safety_invalid or r.disengagements or loop.crossing_x is None:
    raise RuntimeError(f"Invalid SIL run: {r.summary()}, {r.can_invalid=}, {r.safety_invalid=}, {r.disengagements=}")
  t, c = r.t - START, r.cols
  if not np.all(c['enabled'][t >= 0.]) or not np.all((c['accel_cmd'] >= -3.5) & (c['accel_cmd'] <= 2.)):
    raise RuntimeError(f"Controls inactive or command out of bounds: {case.name}")
  hit = contact_time(case, t, c['x'], loop.crossing_x)
  # The virtual car has no crash dynamics. Discard everything after first contact.
  keep = (t >= 0.) & (t <= (hit if hit is not None else t[-1]))
  seen = t[keep & (c['lead_present'] > 0.)]
  return Outcome(case.name, plant, mode, case.kph, case.gap,
                 float(seen[0]) if len(seen) else None, hit, float(np.interp(hit, t, c['v_true']) * 3.6) if hit is not None else None,
                 max(0., float(-c['a_true'][keep].min())), float(c['v_true'][-1] * 3.6) if hit is None else None)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--csv", type=Path, required=True)
  parser.add_argument("--jobs", type=int, default=4)
  args = parser.parse_args()
  jobs = [(case, plant, mode) for case in cases() for plant in PLANTS for mode in MODES]
  with ProcessPoolExecutor(args.jobs) as pool:
    rows = list(pool.map(evaluate, *zip(*jobs, strict=True)))
  with args.csv.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(asdict(rows[0])), lineterminator="\n")
    writer.writeheader()
    for row in rows:
      writer.writerow({k: round(v, 3) if isinstance(v, float) else v for k, v in asdict(row).items()})
  for mode in MODES:
    subset = [r for r in rows if r.mode == mode]
    print(f"{mode}: {sum(r.contact_s is not None for r in subset)}/{len(subset)} contacts (synthetic inputs only)")


if __name__ == "__main__":
  main()
