"""Desktop amber timing and queued stop audit. Only green can grant permission.

Each duration is replayed independently in the prior synthetic RouteEngine
harness. Truth clocks, crossing color and stopping margins are scorer-only.
"""
import argparse
from collections.abc import Callable
from dataclasses import dataclass
from itertools import product
from math import ceil, inf
from pathlib import Path
from unittest.mock import patch

from openpilot.tools.corolla_sil import turn_signal as ts
from openpilot.tools.corolla_sil.road_eval import write
from openpilot.tools.corolla_sil.turn_reroute import Trip

ARMS = ("near", "pace", "watch", "resume", "crawl", "edge")
ROADS = ("clean", "later")
DURATIONS = (0., .5, 1., 2., 3.)
ROLLING = tuple(i / 4. for i in range(-8, 13))
RESTART = tuple(i / 4. for i in range(1, 14))
SCENES = (("open", 0.), ("closed", 0.), *(("rolling", x) for x in ROLLING), *(("restart", x) for x in RESTART), ("long", 4.), ("long", 6.))
LINE = 108. - ts.tl.ORIGIN - ts.tf.RADIUS


@dataclass(frozen=True)
class Phase:
  start: float
  end: float

  def color(self, time: float, duration: float) -> str:
    if time < self.start - 1e-9:
      return "R"
    if time < self.end - 1e-9:
      return "G"
    return "Y" if time < self.end + duration - 1e-9 else "R"

  def deadlines(self) -> tuple[int, int]:
    """First 10 Hz opportunity at or after yellow, then first possible received 5 Hz capture."""
    return ceil(10. * self.end - 1e-9), 2 * ceil(5. * self.end - 1e-9) + 3


def schedule(speed: float, scenario: str, shift: float) -> Phase:
  if speed not in (3., 4.) or (scenario, shift) not in SCENES:
    raise ValueError("Unsupported amber schedule")
  nominal = LINE / speed
  if scenario == "rolling":
    return Phase(0., nominal + shift)
  if scenario in ("restart", "long"):
    start = nominal + 3.5
    return Phase(start, start + shift)
  return Phase(0. if scenario == "open" else inf, inf)


@dataclass(frozen=True)
class State:
  distance: float
  speed: float
  queued: tuple[float, ...]

  def stop_margin(self, line: float = LINE) -> float:
    """Distance left at rest under a new zero-speed request. Preserve pending ramps."""
    distance, v = self.distance, self.speed
    for desired in self.queued:
      after = max(v - .2, min(v + .2, desired))
      distance += (v + after) * .05
      v = after
    # All speeds in this experiment are multiples of the 0.2 m/s increment.
    return line - distance - v**2 / 4.


class Monitor(ts.Gate):
  """Retain the first-stop record on re-arming. Pending launches cannot count as a settled stop."""
  def __init__(self, motion: ts.Motion, recheck: bool, extra: Callable[[int, float], ts.Packet] | None = None):
    super().__init__(False, 3)
    self.motion = motion
    self.recheck = recheck
    self.stops: list[int] = []
    self.release: int | None = None
    self.extra = extra
    self.cancel: int | None = None

  def receive(self, tick: int) -> None:
    # Post hoc: after restart, keep taking packets in the half-meter
    # interval beyond the original watch cutoff. Same sensor and queue.
    front = self.motion.distance + ts.tf.RADIUS
    if (self.extra is not None and self.station is not None and self.allow is not None and self.release is not None
        and front + .5 < self.station <= front + 1.):
      if tick % 2 == 0:
        self.queue.append(self.extra(tick, self.motion.distance))
      super().receive(tick)
      if ts.permission(tick, tuple(self.seen), self.station, False) is None:
        self.cancel, self.allow, self.check = tick, None, None
    else:
      super().receive(tick)

  def act(self, tick: int, speed: float, station: float) -> str:
    if self.station is not None and self.allow is None and self.stop is None and speed == 0. and any(self.motion.queue):
      return "brake"
    response = super().act(tick, speed, station)
    if self.stop == tick:
      self.stops.append(tick)
    if response == "go" and self.stop is not None:
      self.release = tick
      if self.recheck:
        # The watch harness now continues sampling and checking the same
        # green criterion as in the rolling case. No permission is added.
        self.stop = None
    return response


def run(speed: float, road: str, scenario: str, shift: float, arm: str, duration: float) -> dict:
  if arm not in ARMS or road not in ROADS or duration not in DURATIONS:
    raise ValueError("Invalid yellow trial")
  phase = schedule(speed, scenario, shift)
  trip = Trip("left", 108., speed)
  trace: list[State] = []

  class Recorded(ts.Motion):
    def advance(self, target: float) -> None:
      trace.append(State(self.distance, self.speed, tuple(self.queue)))
      if arm in ("crawl", "edge") and gate.release is not None and gate.station is not None and self.distance + ts.tf.RADIUS < gate.station:
        target = min(target, 1.)
      super().advance(target)

  def capture(tick, odometer):
    return ts.observe("go", trip, tick, odometer)[0]

  motion = Recorded(speed)
  gate = Monitor(motion, arm in ("resume", "crawl", "edge"), capture if arm == "edge" else None)

  def arrow(scene, lamp, time, nominal):
    # Adjacent arrows remain red throughout the center's amber phase.
    state = phase.color(time, duration)
    return state == ("G" if lamp == 0 else "R")

  selection = "watch" if gate.recheck else arm
  with (patch.object(ts, "green", arrow), patch.object(ts, "Gate", lambda *_: gate), patch.object(ts, "Motion", lambda _: motion)):
    row = ts.run(trip, road, "go", selection)
  if row["spur"] or row["wrong_lamp"] or row["outcome"] not in ("arrived", "red", "signal_help"):
    raise RuntimeError(f"Check physical route and lamp assumptions: {row}")

  entry = row["entry_s"]
  color = "-" if entry is None else phase.color(entry, duration)
  if (row["outcome"] == "red") != (color in ("R", "Y")):
    raise RuntimeError("Inconsistent entry decision")
  outcome = row["outcome"]
  if outcome == "red":
    outcome = "initial" if entry < phase.start - 1e-9 else "late"

  def margin(tick: int) -> float | None:
    if tick >= len(trace) or (entry is not None and tick / 10. >= entry - 1e-9):
      return None
    return trace[tick].stop_margin()

  instant = delivered = None
  if phase.end != inf:
    instant, delivered = map(margin, phase.deadlines())
  return {"v": speed, "road": road, "scene": scenario, "shift": shift, "arm": arm, "outcome": outcome,
          "choice_s": row["choice_s"], "stop_s": ts.seconds(gate.stops[0]) if gate.stops else None,
          "release_s": ts.seconds(gate.release), "withdraw_s": row["withdraw_s"] if gate.cancel is None else ts.seconds(gate.cancel),
          "restop_s": ts.seconds(gate.stops[1]) if len(gate.stops) > 1 else None,
          "margin_m": row["margin_m"], "entry_s": entry, "instant_m": instant, "delivery_m": delivered, "color": color}


def sweep(speed: float, road: str, scenario: str, shift: float, arm: str) -> dict:
  """The selected B lamp changes green-to-closed at the same instant in all five trials."""
  trials = [run(speed, road, scenario, shift, arm, duration) for duration in DURATIONS]
  result = trials[0]
  colors = "".join(trial.pop("color") for trial in trials)
  if any(other != result for other in trials[1:]):
    raise RuntimeError("An amber length changed behavior; do not pool")
  return {**result, "colors": colors}


def cases():
  for speed, road, (scenario, shift), arm in product((3., 4.), ROADS, SCENES, ARMS):
    yield sweep(speed, road, scenario, shift, arm)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  write(args.csv, list(cases()))


if __name__ == "__main__":
  main()
