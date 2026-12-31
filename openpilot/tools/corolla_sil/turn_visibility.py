"""Desktop visibility and speed-uncertainty audit over the previous oncoming-car grid.

Only the instrument simulator uses scripted visibility. The selectors see
delayed packets, a local junction station and the queued synthetic speeds.
Counterfactual stop and sight distances are computed off the light-only run.
"""
import argparse
from dataclasses import dataclass
from itertools import product
from math import isfinite, pi
from pathlib import Path
from unittest.mock import patch

import numpy as np

from openpilot.tools.corolla_sil import turn_clearance as tc
from openpilot.tools.corolla_sil.road_eval import write
from openpilot.tools.corolla_sil.turn_reroute import Trip

RANGES = (16, 48, 60, 68, 84)
ERROR = .15 + .125  # injected measurement jitter plus half the rounding step
MAP_ERROR = .5
EXIT_DISTANCE = tc.RADIUS * pi / 2. + tc.LANE + tc.WIDTH / 2. + tc.LENGTH - 2. * tc.RADIUS
State = tc.ty.State


@dataclass(frozen=True)
class Profile:
  reach: int
  report: int | None
  method: str
  bound: float = 10.
  reveal: bool = False
  miss: bool = False


PROFILES = {f"{m}{z}": Profile(z, z, m) for z, m in product((16, 60, 68, 84), ("held", "bound", "view"))}
PROFILES.update({"high": Profile(16, 84, "view"), "low": Profile(84, 16, "view"),
                 "lost": Profile(84, None, "view"), "slow": Profile(60, 60, "view", 6.),
                 "view48": Profile(48, 48, "view"), "slow48": Profile(48, 48, "view", 6.),
                 "reveal": Profile(16, 16, "view", reveal=True), "miss": Profile(84, 84, "view", miss=True)})


def measure(tick: int, d: float, arrival: float | None, reach: int) -> float | None:
  """The same delayed oncoming sensor as turn_clearance, with adjustable cut-off."""
  if reach not in RANGES or tick < 0 or tick % 2:
    raise ValueError("Invalid range capture")
  if arrival is None:
    return None
  ahead = tc.CORNER + tc.SPEED * (arrival - tick / 10.) - d
  if not -5. <= ahead <= reach:
    return None
  return d + round((ahead + (.09, -.15, .13, -.04)[tick // 2 % 4]) * 4.) / 4.


def possible(frames, tick: int, station: float) -> bool:
  """Enlarge the prior two-hit conflict interval. No reliance on the actual traffic speed."""
  if len(frames) != 2:
    return False
  (start, a), (end, b) = frames
  if a is None or b is None or end - start != 2 or not 0 <= tick - end <= 5:
    return False
  low, high = max(2., (a - b - 2. * ERROR) * 5.), min(20., (a - b + 2. * ERROR) * 5.)
  age = (tick - end) / 10.
  remaining = b - station
  return (low <= high and remaining - ERROR - MAP_ERROR <= 5. + high * (5. + age)
          and remaining + ERROR + MAP_ERROR >= -5. + low * age)


def required(state: State, speed: float, station: float, old_d: float, age: float, bound: float) -> float:
  """Required measured distance from the older capture's origin, if authorized now.

  Project the synthetic speed queue assuming no subsequent interruption.
  Each state is local odometry, not a physical intersection coordinate.
  """
  if speed not in (3., 4.) or not 0. <= age <= 1. or not 0. < bound <= 20. or old_d > state.distance:
    raise ValueError("Invalid forecast")
  d, v = state.distance, state.speed
  for i in range(120):
    target = state.queued[i] if i < len(state.queued) else speed
    after = round(v + max(-.2, min(.2, target - v)), 8)
    d += .05 * (v + after)
    v = after
    if d > station + MAP_ERROR + EXIT_DISTANCE:
      near_edge = station + MAP_ERROR + (tc.WIDTH + tc.LENGTH) / 2.
      return near_edge - old_d + bound * (age + (i + 1) / 10.)
  raise RuntimeError("Projection did not leave the lane")


@dataclass(frozen=True)
class Sight:
  capture: int
  odometer: float
  estimate: float | None


class ViewGate(tc.YieldCheck):
  """Additive vetoes only. A sight estimate is independent of detected targets."""
  def __init__(self, motion, capture, hold, speed: float, method: str, bound: float, reporter):
    super().__init__(motion, capture, hold)
    self.speed = speed
    self.method = method
    self.bound = bound
    self.reporter = reporter
    self.views: dict[int, Sight] = {}
    self.need: float | None = None

  def receive(self, tick: int) -> None:
    follow = (self.method == "follow" and self.allow is not None and self.station is not None
              and self.motion.distance + tc.RADIUS + 1. < self.station)
    if follow and tick % 2 == 0:
      # The prior experiment did not take oncoming samples after green approval.
      self.pending.append((tick, self.capture(tick, self.motion.distance)))
    if self.allow is None and tick % 2 == 0:
      self.views[tick] = Sight(tick, self.motion.distance, self.reporter(tick, self.motion.distance))
    super().receive(tick)
    if follow and possible(self.recent, tick, self.station):
      self.cancel, self.allow, self.check = tick, None, None
      self.until = tick + self.hold

  def insufficient(self, tick: int, station: float) -> bool:
    if len(self.recent) < 2:
      return True
    (a, old), (b, new) = self.recent
    if b - a != 2 or not 3 <= tick - b <= 5:
      return True
    # Read only sight estimates whose corresponding sensor packets have arrived.
    report = self.views[a]
    m = self.motion
    need = required(State(m.distance, m.speed, tuple(m.queue)), self.speed, station,
                    report.odometer, (tick - a) / 10., self.bound)
    if self.need is None:
      self.need = need
    return report.estimate is None or report.estimate - .5 < need or (old is None) != (new is None)

  def act(self, tick: int, speed: float, station: float) -> str:
    if self.method != "held" and possible(self.recent, tick, station):
      self.until = tick + self.hold
    since = 0 if self.station is None else self.stop if self.stop is not None else tick
    if (self.method in ("view", "follow") and tc.ts.permission(tick, tuple(self.seen), station, False, since) is not None
        and self.insufficient(tick, station)):
      self.until = max(self.until, tick)
    return super().act(tick, speed, station)


def replay(speed: float, road: str, plan: str, arrival: float | None, profile: Profile) -> tuple[tc.Replay, float | None]:
  gates = []

  def report(tick, d):
    estimate = 84 if profile.reveal and d >= 40. else profile.report
    if estimate is None:
      return None
    return estimate + (-.5, 0., .5, 0.)[tick // 2 % 4]

  def gate(motion, capture, hold):
    obj = ViewGate(motion, capture, hold, speed, profile.method, profile.bound, report)
    gates.append(obj)
    return obj

  def sensor(tick, odometer, approach, hidden):
    reach = 84 if profile.reveal and odometer >= 40. else profile.reach
    return None if profile.miss else measure(tick, odometer, approach, reach)

  if profile.method == "follow":
    # The older yellow audit rejects green-line overruns as outside its grid.
    # Keep these outcomes explicitly in the new follow-up.
    motion = tc.ts.Motion(speed)
    obj = gate(motion, lambda tick, d: sensor(tick, d, arrival, False), 10)
    return follow_replay(speed, road, plan, obj), obj.need
  with patch.object(tc, "YieldCheck", gate), patch.object(tc, "measure", sensor):
    run = tc.replay(speed, road, plan, arrival, "held")
  obj, = gates
  return run, obj.need


def follow_replay(speed: float, road: str, plan: str, gate: ViewGate) -> tc.Replay:
  phase = tc.ty.schedule(speed, plan, tc.PLANS[plan])
  motion = gate.motion
  samples = [(0., speed)]
  advance = motion.advance
  requested = speed

  def record(target):
    nonlocal requested
    requested = target
    advance(target)
    samples.append((motion.distance, motion.speed))

  def arrow(scene, lamp, time, nominal):
    return phase.color(time, 2.) == ("G" if lamp == 0 else "R")

  with (patch.object(tc.ts, "Motion", lambda _: motion), patch.object(tc.ts, "Gate", lambda *_: gate),
        patch.object(tc.ts, "green", arrow), patch.object(motion, "advance", record)):
    row = tc.ts.run(Trip("left", 108., speed), road, "go", "watch")
  if row["spur"] or row["wrong_lamp"] or row["outcome"] not in ("arrived", "signal_help", "red", "overrun"):
    raise RuntimeError(f"Unexpected route: {row}")
  row["release_s"] = tc.ts.seconds(gate.release)
  row["stop_s"] = tc.ts.seconds(gate.stops[0]) if gate.stops else None
  row["restop_s"] = tc.ts.seconds(gate.stops[1]) if len(gate.stops) > 1 else None
  if gate.cancel is not None:
    row["withdraw_s"] = tc.ts.seconds(gate.cancel)
  row["color"] = "-" if row["entry_s"] is None else phase.color(row["entry_s"], 2.)
  if row["outcome"] in ("red", "overrun"):
    if row["outcome"] == "red":
      row["outcome"] = "initial" if row["entry_s"] < phase.start else "late"
    for _ in range(100):
      if motion.distance > tc.CLEAR or (motion.speed == 0. and not any(motion.queue) and requested == 0.):
        break
      record(requested)
    else:
      raise RuntimeError("Unresolved continuation")
  d, v = np.asarray(samples).T
  return tc.Replay(row, tc.PathTrace(d, v), tc.ts.seconds(gate.warning), tc.ts.seconds(gate.veto))


def reference(speed: float, road: str, plan: str) -> tuple[tc.Replay, list[State]]:
  """Only the scorer records the unaltered queue before each baseline decision."""
  states = []
  advance = tc.ts.Motion.advance

  def record(motion, desired):
    states.append(State(motion.distance, motion.speed, tuple(motion.queue)))
    advance(motion, desired)

  with patch.object(tc.ts.Motion, "advance", record):
    result = tc.replay(speed, road, plan, None, "light")
  return result, states


def range_at(tick: int, path: list[State], arrival: float) -> float | None:
  """Ground truth reach for two complete packets by this decision, used only for scoring."""
  if not isfinite(arrival) or not 5 <= tick < len(path):
    raise ValueError("Unsupported decision")
  fresh = (tick - 3) // 2 * 2
  readings = [tc.CORNER + tc.SPEED * (arrival - k / 10.) - path[k].distance for k in (fresh - 2, fresh)]
  return max(0., *readings) if min(readings) >= -5. else None


def audit(baseline: tc.Replay, states: list[State], arrival: float | None) -> dict:
  grant = round(10. * (baseline.row["release_s"] or baseline.row["choice_s"]))
  last = max(i for i, state in enumerate(states) if state.stop_margin() >= -1e-8)
  fresh = (grant - 3) // 2 * 2
  a, b = (measure(i, states[i].distance, arrival, 84) for i in (fresh - 2, fresh))
  return {"grant_s": grant / 10., "last_stop_s": last / 10., "line_m": tc.ty.LINE - states[last].distance,
          "speed_est": None if a is None or b is None else (a - b) * 5.,
          "grant_range_m": None if arrival is None else range_at(grant, states, arrival),
          "stop_range_m": None if arrival is None else range_at(last, states, arrival)}


def cases():
  for speed, road, plan in product((3., 4.), tc.ty.ROADS, tc.PLANS):
    phase = tc.ty.schedule(speed, plan, tc.PLANS[plan])
    origin = tc.ty.LINE / speed if plan == "rolling" else phase.start
    base, states = reference(speed, road, plan)
    for offset in (None, *tc.OFFSETS):
      arrival = None if offset is None else origin + offset
      row = {"v": speed, "road": road, "plan": plan, "offset": offset, **audit(base, states, arrival),
             "light": base.row["outcome"] if arrival is None else tc.score(base, arrival)["outcome"]}
      for key, profile in PROFILES.items():
        run, need = replay(speed, road, plan, arrival, profile)
        if key == "view84":
          row["need_m"] = need
        row[key] = run.row["outcome"] if arrival is None else tc.score(run, arrival)["outcome"]
      yield row


def follow_cases():
  """Post hoc comparison under the same underestimated speed bound."""
  for speed, road, plan in product((3., 4.), tc.ty.ROADS, tc.PLANS):
    phase = tc.ty.schedule(speed, plan, tc.PLANS[plan])
    origin = tc.ty.LINE / speed if plan == "rolling" else phase.start
    for offset in (None, *tc.OFFSETS):
      arrival = None if offset is None else origin + offset
      record = {"v": speed, "road": road, "plan": plan, "offset": offset}
      for label, profile in (("before", PROFILES["slow48"]), ("after", Profile(48, 48, "follow", 6.))):
        run, _ = replay(speed, road, plan, arrival, profile)
        record[label] = run.row["outcome"] if arrival is None else tc.score(run, arrival)["outcome"]
        if label == "after":
          for key in ("release_s", "withdraw_s", "restop_s", "margin_m", "entry_s", "color"):
            record[key] = run.row[key]
          record["stall_m"] = tc.score(run, arrival)["past_m"] if arrival is not None else None
      yield record


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--csv", type=Path, required=True)
  parser.add_argument("--follow", action="store_true", help="Replay the post-release comparison instead of the main grid")
  args = parser.parse_args()
  write(args.csv, list(follow_cases() if args.follow else cases()))


if __name__ == "__main__":
  main()
