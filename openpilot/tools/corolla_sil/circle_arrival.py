"""Desktop only. Gate isolated roundabout arrival state with synthetic wheel and yaw increments."""
import argparse
import csv
from dataclasses import dataclass, replace
from itertools import product
from math import asin, ceil, cos, degrees, hypot, isfinite, pi, radians, sin, sqrt
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from openpilot.selfdrive.navigation import helpers, navd
from openpilot.selfdrive.navigation.route import local_meters
from openpilot.tools.corolla_sil import circle_missed as cm
from openpilot.tools.corolla_sil import nav_circle as nc
from openpilot.tools.corolla_sil.junction_nav import _point
from openpilot.tools.corolla_sil.navigation_arrival import _Receiver
from openpilot.tools.corolla_sil.navigation_gap import EXTERNAL, _Params

METHODS = ("confirm", "now", "wait")
PARALLEL = {"fork4": 4., "fork6": 6.}
SCENES = {
  "direct": ("clean", "noise"),
  "lap": ("clean", "restore", "down", "lag2", "lag3", "missing", "yaw_plus", "yaw_minus", "scale", "anchor"),
  "ghost": ("clean", "restore", "down", "lag2", "lag3", "missing", "yaw_plus", "yaw_minus", "scale", "linked"),
  "fork6": ("clean", "anchor", "yaw_plus", "yaw_minus"),
  "fork4": ("clean",),
}
BOOT_ONLY = ("changed", "creep")
CALIBRATION = {
  "direct": ("clean",),
  "lap": ("clean", "yaw_plus", "yaw_minus", *BOOT_ONLY),
  "ghost": ("clean", "linked"),
  "fork6": ("clean", "yaw_plus", "yaw_minus", *BOOT_ONLY),
  "fork4": ("clean",),
}


def methods(road: str, fault: str) -> tuple[str, ...]:
  if fault in BOOT_ONLY:
    return ("wait", "cal") if fault in CALIBRATION.get(road, ()) else ()
  if fault not in SCENES.get(road, ()):
    return ()
  return (*METHODS, "cal") if fault in CALIBRATION[road] else METHODS


@dataclass(frozen=True)
class Burst:
  stamp: int  # k stands for increments measured in (k - 1, k]
  increments: tuple[tuple[float, float], ...]  # wheel meters, signed CCW yaw degrees


@dataclass(frozen=True)
class Trace:
  stamp: int
  points: tuple[tuple[float, float], ...]  # 11 samples relative to first GPS fix


class Integrator:
  """No position refresh from reported GPS after initial alignment."""

  def __init__(self, bearing: float, bias: float = 0.):
    self.x = self.y = 0.
    self.yaw = radians(90. - bearing)
    self.bias = bias
    self.stamp = 0
    self.lost = False

  def consume(self, burst: Burst) -> Trace | None:
    if (self.lost or burst.stamp != self.stamp + 1 or len(burst.increments) != 10 or
        any(not isfinite(d) or d < 0. or not isfinite(dyaw) for d, dyaw in burst.increments)):
      self.lost = True
      return None
    points = [(self.x, self.y)]
    for distance, change in burst.increments:
      self.yaw += radians(change - self.bias / 10.)
      self.x += distance * cos(self.yaw)
      self.y += distance * sin(self.yaw)
      points.append((self.x, self.y))
    self.stamp = burst.stamp
    return Trace(burst.stamp, tuple(points))


def estimate_bias(samples: tuple[tuple[float, float], ...]) -> float:
  """CCW degrees per second from 51 cumulative wheel and yaw readings, ending at startup."""
  if len(samples) != 51 or any(not isfinite(d) or not isfinite(y) for d, y in samples):
    raise ValueError("Expected five seconds of finite 10 Hz samples")
  if sum(abs(samples[i][0] - samples[i - 1][0]) for i in range(1, 51)) > .10:
    return 0.
  return (samples[-1][1] - samples[0][1]) / 5.


class Review:
  """A pending positive decision is scoped to one route, destination and continuous valid guidance."""

  def __init__(self, max_age: int):
    self.max_age = max_age
    self.route = self.goal = None
    self.pending: list[int] = []
    self.tick = -1

  def check(self, t: int, route, goal, valid: bool, proposed: bool, evidence: Trace | None) -> float | None:
    if route is not self.route or goal != self.goal or t != self.tick + 1 or not valid:
      self.pending.clear()
    self.route, self.goal, self.tick = route, goal, t
    if not valid or route is None or goal is None:
      return None
    self.pending = [k for k in self.pending if 0 <= t - k <= self.max_age]
    if proposed:
      self.pending.append(t)
    if evidence is None or evidence.stamp not in self.pending:
      return None
    self.pending.remove(evidence.stamp)
    return min(hypot(x - goal[0], y - goal[1]) for x, y in evidence.points)


# Fixture only. The second departure may follow the correct road, the next exit, or a parallel branch.
def startup(fault: str) -> tuple[tuple[float, float], ...]:
  """Synthetic pre-trip motion ends at the first GPS fix. No future samples enter the bias estimate."""
  drift = {"yaw_plus": .1, "yaw_minus": -.1, "changed": -.1}.get(fault, 0.)
  rate, speed = (.1, .012) if fault == "creep" else (0., 0.)
  return tuple((round(speed * (k + 50) / 10., 2), round((rate + drift) * k / 10. + .15 * sin(.71 * k), 1)) for k in range(-50, 1))


def exit_at(trip: nc.Trip, road: str) -> float:
  return trip.target + (0. if road == "direct" else nc.CIRCUMFERENCE) + (8. if road == "ghost" else 0.)


def heading(trip: nc.Trip, road: str, traveled: float) -> float:
  """Physical angle (CCW from east). No GPS samples or map projections enter this source."""
  s = traveled - nc.APPROACH
  mirror = 0. if trip.entry == "west" else pi
  if s < 0.:
    return mirror
  exit_s = exit_at(trip, road)
  if s < exit_s:
    return mirror + 1.5 * pi + s / nc.RADIUS
  bend = asin(PARALLEL[road] / 12.) if road in PARALLEL and s < exit_s + 12. else 0.
  return mirror + pi + exit_s / nc.RADIUS + bend


def measured(trip: nc.Trip, road: str, fault: str, t: int) -> Burst | None:
  """Delivery by time t. Uniform wheel travel and noisy midpoint angles sampled at 10 Hz."""
  stamp = t - {"lag2": 2, "lag3": 3}.get(fault, 0)
  if stamp <= 0 or (fault == "missing" and stamp == 20):
    return None
  source = "lap" if fault == "linked" else road
  drift = {"yaw_plus": .1, "yaw_minus": -.1}.get(fault, 0.)
  scale = 1.1 if fault == "scale" else 1.

  def readings(k: int):
    angle = heading(trip, source, max(0., (k - .5) * trip.speed / 10.))
    wheel = round(scale * k * trip.speed / 10. + .01 * sin(.43 * k), 2)
    gyro = round(degrees(angle) + drift * k / 10. + .15 * sin(.71 * k), 1)
    return wheel, gyro

  previous, yaw = readings((stamp - 1) * 10)
  increments = []
  for n in range(10):
    current, angle = readings((stamp - 1) * 10 + n + 1)
    increments.append((current - previous, (angle - yaw + 180.) % 360. - 180.))
    previous, yaw = current, angle
  return Burst(stamp, tuple(increments))


def fix(trip: nc.Trip, road: str, fault: str, t: int) -> cm.Observation:
  # Report the planned street even on wrong branches. This is the same GPS stream as R43.
  mode = "noise" if fault == "noise" else "follow" if road == "direct" else "miss"
  obs, _ = cm.sample(trip, mode, t)
  if fault == "anchor" and not t:
    # A shared 2.5 m position error at initialization only.
    angle = pi + trip.target / nc.RADIUS + (pi if trip.entry == "east" else 0.)
    x, y, _ = trip.position(-nc.APPROACH)
    return replace(obs, location=_point(x + 2.5 * sin(angle), y - 2.5 * cos(angle)))
  return obs


def closest(trip: nc.Trip, road: str, t: int) -> float:
  """Scorer only. Continuous minimum through t; before the first target use the 48 m lower bound."""
  past = t * trip.speed - nc.APPROACH - trip.target
  if road not in PARALLEL:
    kind = "ghost" if road == "ghost" else "follow" if road == "direct" else "miss"
    return cm.closest(kind, past)
  distance = max(0., past - nc.CIRCUMFERENCE)
  side = PARALLEL[road]
  f = min(1., distance / 12.)
  progress = f * sqrt(12. ** 2 - side ** 2) + max(0., distance - 12.)
  return hypot(max(0., nc.STREET - progress), f * side)


def current_gap(trip: nc.Trip, road: str, t: int) -> float:
  """Instantaneous straight-line distance, evaluated separately from any earlier proximity."""
  s = t * trip.speed - nc.APPROACH
  turn = exit_at(trip, road)
  if s >= turn and road in PARALLEL:
    d = s - turn
    side = PARALLEL[road]
    f = min(d / 12., 1.)
    return hypot(nc.STREET - f * sqrt(144. - side ** 2) - max(0., d - 12.), f * side)
  x, y, _ = nc.pose(s, int(turn))
  a, b, _ = nc.pose(trip.target + nc.STREET, trip.target)
  return hypot(x - a, y - b)


def replay(trip: nc.Trip, road: str, fault: str, method: str) -> dict:
  if (method not in methods(road, fault) or trip.entry not in nc.ENTRIES or trip.side not in nc.SIDES
      or trip.layout != "close" or trip.speed not in nc.SPEEDS):
    raise ValueError("Unsupported roundabout arrival test")
  service = cm.Service(cm.initial(trip, False), {"restore": 1, "down": -1}.get(fault, 0))
  params = _Params(NavDestination={"longitude": service.goal[0], "latitude": service.goal[1]})
  sm = _Receiver()
  clock = SimpleNamespace(monotonic=lambda: sm.recv_time[EXTERNAL])
  packets = []
  pm = SimpleNamespace(send=lambda topic, msg: packets.append(msg) if topic == "navInstruction" else None)
  anchor = fix(trip, road, fault, 0)
  bias = estimate_bias(startup(fault)) if method == "cal" else 0.
  motion = Integrator(anchor.bearing, bias)
  review = Review(2 if method in ("wait", "cal") else 0)
  duration = ceil((nc.APPROACH + exit_at(trip, "direct" if road == "direct" else "lap") + nc.STREET + 36.) / trip.speed)
  proposal = checked = evidence_s = visit = remove = zero = None
  min_check = None
  with (patch.object(navd, "os", environ={"MAPBOX_TOKEN": "offline"}), patch.object(navd, "requests", service),
        patch.object(helpers, "time", clock), patch.object(navd, "cloudlog") as logger):
    engine = cm.Confirmed(sm, pm, params=params)
    for t in range(duration + 1):
      obs = fix(trip, road, fault, t)
      sm.consume(obs)
      sm[EXTERNAL].speed = trip.speed + .2 * (-1) ** t
      service.tick = t
      prev_route, prior = engine.route, engine.visited_destination
      count = len(service.calls)
      engine.update()
      if logger.exception.called or len(packets) != t + 1 or not service.calls:
        raise RuntimeError("Unexpected navd failure")
      msg = packets[-1]
      if len(service.calls) > count:
        _, origin, steps = service.calls[-1]
        if origin != obs.location or (steps and engine.route is not steps) or (not steps and (engine.route is not None or msg.valid)):
          raise RuntimeError("Unexpected route request or response")
      if "NavDestination" not in params:
        if not prior or msg.valid:
          raise RuntimeError("Unexpected removal")
        remove = t
        break
      if msg.valid and msg.navInstruction.maneuverType == "arrive" and msg.navInstruction.maneuverDistance <= .01 and zero is None:
        zero = t

      # Review only *new* arrival transitions after navd sent its message, before the next update can remove the destination.
      prior = prior and prev_route is engine.route
      proposed = engine.visited_destination and not prior
      if proposed and proposal is None:
        proposal = t
      if method != "confirm":
        burst = measured(trip, road, fault, t)
        evidence = motion.consume(burst) if burst is not None else None
        goal = engine.requested_destination()
        local_goal = tuple(local_meters(goal, anchor.location)) if goal is not None else None
        valid = msg.valid and engine.nav_destination == goal and not prior
        gap = review.check(t, engine.route, local_goal, valid, proposed, evidence)
        if gap is not None:
          min_check = gap if min_check is None else min(min_check, gap)
          if checked is None:
            checked = t
        if not prior:
          engine.visited_destination = bool(gap is not None and gap <= navd.ARRIVAL_TOLERANCE)
          if engine.visited_destination and evidence is not None and visit is None:
            evidence_s = evidence.stamp
      if engine.visited_destination and visit is None:
        visit = t

  # No path labels, physical distances or future samples enter the review.
  requests = service.calls[1:]
  arrived = next((t for t in range(duration + 1) if closest(trip, road, t) <= 5.), None)
  visit_gap = closest(trip, road, visit) if visit is not None else None
  remove_gap = closest(trip, road, remove) if remove is not None else None
  wrong = road in ("ghost", "fork6", "fork4")
  return {"entry": trip.entry, "side": trip.side, "speed_mps": trip.speed, "road": road, "fault": fault, "method": method,
          "bias_dps": bias if method == "cal" else None, "ticks": len(packets),
          "requests": len(requests), "no_route": sum(not steps for _, _, steps in requests),
          "adopt_s": next((k for k, _, steps in requests if steps), None),
          "proposal_s": proposal, "check_s": checked, "min_check_m": min_check, "evidence_s": evidence_s, "visit_s": visit,
          "visit_gap_m": visit_gap, "remove_s": remove, "remove_gap_m": remove_gap, "zero_s": zero,
          "zero_gap_m": current_gap(trip, road, zero) if zero is not None else None, "reached_s": arrived,
          "false_visit": int(visit_gap is not None and visit_gap > 5.), "false_remove": int(remove_gap is not None and remove_gap > 5.),
          "wrong_visit": int(wrong and visit is not None), "wrong_remove": int(wrong and remove is not None),
          "miss_visit": int(not wrong and visit is None), "miss_remove": int(not wrong and remove is None)}


def cases():
  for entry, side, speed in product(nc.ENTRIES, nc.SIDES, nc.SPEEDS):
    for road, faults in SCENES.items():
      for fault in dict.fromkeys((*faults, *CALIBRATION[road])):
        for method in methods(road, fault):
          yield replay(nc.Trip(entry, side, "close", speed), road, fault, method)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  with args.csv.open("w", newline="") as f:
    writer = None
    for row in cases():
      if writer is None:
        writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
        writer.writeheader()
      writer.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})


if __name__ == "__main__":
  main()
