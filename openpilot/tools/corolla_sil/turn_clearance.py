"""Offline navigation turn and oncoming-car replay. No real sensors or controls.

The signal-only and yielding selectors see the same delayed light packets.
The added test can veto a release; it cannot grant one. The other driver's
clock, physical footprint, and crossing score are separate from the selector.
"""
import argparse
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from itertools import product
from math import isfinite, pi
from pathlib import Path
from unittest.mock import patch

import numpy as np

from openpilot.tools.corolla_sil import turn_signal as ts
from openpilot.tools.corolla_sil import turn_yellow as ty
from openpilot.tools.corolla_sil.road_eval import write

SPEED = 8.
RADIUS = 5.
LENGTH, WIDTH = 4.63, 1.8
LANE = 3.5
CORNER = ty.LINE + RADIUS
CLEAR = ty.LINE + RADIUS * pi / 2. + LANE + WIDTH / 2. + LENGTH - RADIUS
PLANS = {"rolling": 3., "long": 6.}
OFFSETS = (0., 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 8., 10.)
ARMS = ("light", "seen", "hidden", "held", "held_hidden")


def warning(frames: tuple[tuple[int, float | None], ...], tick: int, station: float) -> bool:
  """Estimate approach speed from two acquired forward ranges, compensated for odometry."""
  if len(frames) != 2:
    return False
  (t0, old), (t1, new) = frames
  if old is None or new is None or t1 - t0 != 2 or not 0 <= tick - t1 <= 5:
    return False
  speed = (old - new) * 5.
  if not 2. <= speed <= 20.:
    return False
  remaining = new - station - speed * (tick - t1) / 10.
  return -5. <= remaining <= 5. + 5. * speed


def measure(tick: int, odometer: float, arrival: float | None, hidden: bool) -> float | None:
  """Synthetic sensor only. The selector receives a station estimate or an empty frame."""
  if tick % 2 or tick < 0:
    raise ValueError("Expected 5 Hz")
  if arrival is None:
    return None
  ahead = CORNER + SPEED * (arrival - tick / 10.) - odometer
  if not -5. <= ahead <= (16. if hidden else 60.):
    return None
  jitter = (.09, -.15, .13, -.04)[tick // 2 % 4]
  return odometer + round(4. * (ahead + jitter)) / 4.


class YieldCheck(ty.Monitor):
  def __init__(self, motion: ts.Motion, capture: Callable[[int, float], float | None], hold: int = 0):
    super().__init__(motion, True)
    self.capture = capture
    self.pending = deque()
    self.recent = deque(maxlen=2)
    self.hold = hold
    self.until = -1
    self.warning: int | None = None
    self.veto: int | None = None

  def receive(self, tick: int) -> None:
    super().receive(tick)
    if self.allow is None and tick % 2 == 0:
      self.pending.append((tick, self.capture(tick, self.motion.distance)))
    while self.pending and self.pending[0][0] + 3 <= tick:
      self.recent.append(self.pending.popleft())

  def act(self, tick: int, speed: float, station: float) -> str:
    if warning(tuple(self.recent), tick, station):
      self.until = tick + self.hold
      if self.warning is None:
        self.warning = tick
    if tick > self.until:
      return super().act(tick, speed, station)
    # Retain all original stopping, restart and timeout checks. Suppress
    # green evidence only for this decision, never synthesize permission.
    since = 0 if self.station is None else self.stop if self.stop is not None else tick
    if self.veto is None and ts.permission(tick, tuple(self.seen), station, False, since) is not None:
      self.veto = tick
    saved, self.seen = self.seen, deque(maxlen=2)
    try:
      return super().act(tick, speed, station)
    finally:
      self.seen = saved


@dataclass(frozen=True)
class PathTrace:
  d: np.ndarray
  v: np.ndarray

  def __post_init__(self):
    if (self.d.ndim != 1 or self.d.shape != self.v.shape or len(self.v) < 2 or not np.isfinite(self.d).all()
        or not np.isfinite(self.v).all() or np.max(self.v) > 4. or np.min(self.v) < 0.
        or not np.allclose(np.diff(self.d), .05 * (self.v[1:] + self.v[:-1]), atol=1e-8, rtol=0.)):
      raise ValueError("Invalid 10 Hz speed or displacement")

  def at(self, times: np.ndarray) -> np.ndarray:
    step = np.clip(times * 10., 0., len(self.d) - 1)
    i = np.minimum(step.astype(int), len(self.d) - 2)
    elapsed = (step - i) / 10.
    return self.d[i] + self.v[i] * elapsed + (self.v[i + 1] - self.v[i]) * 5. * elapsed**2

  def passed(self, station: float) -> float | None:
    i = int(np.searchsorted(self.d, station + 1e-8))
    if i == len(self.d):
      return None
    if i == 0:
      return 0.
    return ts.entry_time(i - 1, station - self.d[i - 1], self.v[i - 1], self.v[i])


def separation(distance: np.ndarray, oncoming_x: np.ndarray) -> np.ndarray:
  """Largest signed separating-axis gap. Nonpositive means contact, including touch.

  x=0 is the first junction center. The front midpoint follows the original
  5 m arc. After the first bend only the northbound exit is relevant.
  """
  beyond = distance - ty.LINE
  angle = np.clip(beyond / RADIUS, 0., pi / 2.)
  c, s = np.cos(angle), np.sin(angle)
  front_x = np.minimum(beyond, 0.) + RADIUS * (s - 1.)
  front_y = RADIUS * (1. - c) + np.maximum(beyond - RADIUS * pi / 2., 0.)
  a, b = LENGTH / 2., WIDTH / 2.
  x = front_x - a * c - oncoming_x
  y = front_y - a * s - LANE
  # Both rectangles have the same dimensions. The opposing car travels due west.
  across = a + a*c + b*s
  along = b + a*s + b*c
  return np.maximum.reduce((np.abs(x) - across, np.abs(y) - along,
                            np.abs(c*x + s*y) - across, np.abs(c*y - s*x) - along))


def contact(path: PathTrace, arrival: float) -> float | None:
  """Search 5 s around center passage. Certify gaps using a fixed axis at each left endpoint.

  On the bend, point speed is at most 4 * (1 + hypot(4.63, .9)/5).
  Add 8 m/s for the other car. If the remaining ambiguous interval cannot
  be localized within 0.1 ms of a witnessed overlap, fail the experiment.
  """
  if not isfinite(arrival) or arrival < 2.5:
    raise ValueError("Expected a complete time window")
  width = .01
  left = arrival - 2.5 + np.arange(500) * width
  first = None
  for _ in range(17):
    gap = separation(path.at(left), (arrival - left) * SPEED)
    hits = left[gap <= 1e-10]
    if len(hits):
      first = float(hits[0])
    possible = left[(gap > 1e-10) & (gap <= 16. * width + 1e-10)]
    if first is not None:
      possible = possible[possible < first - .0001]
    if not len(possible):
      return first
    width /= 2.
    left = np.column_stack((possible, possible + width)).ravel()
  raise RuntimeError("Contact boundary unresolved")


@dataclass(frozen=True)
class Replay:
  row: dict
  trace: PathTrace
  alert: float | None
  veto: float | None


def replay(speed: float, road: str, plan: str, arrival: float | None, arm: str) -> Replay:
  if arm not in ARMS or plan not in PLANS:
    raise ValueError("Unsupported turn trial")
  samples = [(0., speed)]
  last_target = speed
  advance = ts.Motion.advance
  gates: list[YieldCheck] = []

  def record(motion, target):
    nonlocal last_target
    last_target = target
    advance(motion, target)
    samples.append((motion.distance, motion.speed))

  def monitor(motion, recheck, extra):
    if not recheck or extra is not None:
      raise ValueError("Expected resume selector")
    source = None if arm == "light" else arrival
    gate = YieldCheck(motion, lambda t, d: measure(t, d, source, arm in ("hidden", "held_hidden")),
                      10 if arm in ("held", "held_hidden") else 0)
    gates.append(gate)
    return gate

  with patch.object(ts.Motion, "advance", record), patch.object(ty, "Monitor", monitor):
    row = ty.run(speed, road, plan, PLANS[plan], "resume", 2.)
  gate, = gates
  if row["outcome"] in ("initial", "late"):
    # The original scorer terminates at forbidden entry. For impact scoring
    # only, apply the unmodified queued motion and hold the final request.
    motion = gate.motion
    for _ in range(100):
      if motion.distance > CLEAR or (motion.speed == 0. and not any(motion.queue) and last_target == 0.):
        break
      advance(motion, last_target)
      samples.append((motion.distance, motion.speed))
    else:
      raise RuntimeError("Unresolved continuation")
  d, v = np.asarray(samples).T
  trace = PathTrace(d, v)
  if trace.passed(ty.LINE) != row["entry_s"]:
    raise RuntimeError("Recorded trajectory and entry differ")
  return Replay(row, trace, ts.seconds(gate.warning), ts.seconds(gate.veto))


def score(run: Replay, arrival: float) -> dict:
  row, path = run.row, run.trace
  hit = contact(path, arrival)
  clear = path.passed(CLEAR) if hit is None else None
  if hit is not None and (row["entry_s"] is None or hit < row["entry_s"]):
    raise RuntimeError("Unexpected conflict outside the bend")
  if hit is not None and any(t is not None and t > hit for t in
                             (run.alert, run.veto, row["stop_s"], row["release_s"], row["withdraw_s"], row["restop_s"])):
    raise RuntimeError("Unexpected post-contact event")
  stall = None
  if hit is None and row["entry_s"] is not None and clear is None:
    if path.v[-1] != 0.:
      raise RuntimeError("Unresolved trajectory")
    stall = (len(path.v) - 1) / 10.
  # A continued traffic-light failure cannot be upgraded to arrival.
  return {"ghost_outcome": row["outcome"], "alert_s": run.alert, "veto_s": run.veto,
          "stop_s": row["stop_s"], "release_s": row["release_s"],
          "withdraw_s": row["withdraw_s"], "restop_s": row["restop_s"], "entry_s": row["entry_s"], "color": row["color"],
          "contact_s": hit, "clear_s": clear, "stall_s": stall, "past_m": float(path.d[-1] - ty.LINE) if stall is not None else None,
          "outcome": "contact" if hit is not None else row["outcome"]}


def cases():
  for speed, road, plan in product((3., 4.), ty.ROADS, PLANS):
    phase = ty.schedule(speed, plan, PLANS[plan])
    origin = ty.LINE / speed if plan == "rolling" else phase.start
    baseline = replay(speed, road, plan, None, "light")
    for arm in ARMS[1:]:
      blank = replay(speed, road, plan, None, arm)
      if blank.row != baseline.row or not np.array_equal(blank.trace.d, baseline.trace.d) or blank.veto is not None:
        raise RuntimeError("Unexpected change without cross traffic")
    for offset in OFFSETS:
      arrival = origin + offset
      for arm in ARMS:
        result = baseline if arm == "light" else replay(speed, road, plan, arrival, arm)
        yield {"v": speed, "road": road, "plan": plan, "offset": offset, "arm": arm, "red_s": phase.end + 2.,
               "arrival_s": arrival, **score(result, arrival)}


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  write(args.csv, list(cases()))


if __name__ == "__main__":
  main()
