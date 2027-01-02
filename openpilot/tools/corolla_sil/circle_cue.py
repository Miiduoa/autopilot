"""Offline receiver for navd instructions. No network, real parameters or vehicle output."""
import argparse
import csv
from dataclasses import dataclass, replace
from itertools import pairwise, product
from math import ceil, cos, degrees, hypot, pi, sin, tan
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from openpilot.selfdrive.navigation import helpers, navd
from openpilot.selfdrive.navigation.route import local_meters
from openpilot.tools.corolla_sil import circle_arrival as ca
from openpilot.tools.corolla_sil import circle_missed as cm
from openpilot.tools.corolla_sil import nav_circle as nc
from openpilot.tools.corolla_sil.junction_nav import _point
from openpilot.tools.corolla_sil.navigation_arrival import Observation, _Receiver
from openpilot.tools.corolla_sil.navigation_gap import EXTERNAL, _Params

METHODS = ("wait", "mask", "reroute")
# Station along the real detour after the intended second exit. GPS may still follow the planned street.
ANGLE = 8. / nc.RADIUS
LENGTH = nc.RADIUS + nc.STREET
BEND = 8. + LENGTH / cos(ANGLE) - nc.RADIUS
FINISH = BEND + LENGTH * tan(ANGLE)
RESTORED = {"early": 28., "mid": 40., "near": 52., "late": 66., "flash": 66., "lag2": 40.,
            "yaw_plus": 40., "retry": 40., "down": 40., "lost": 40., "flash_lag": 66., "late_lag": 66., "retry_lag": 40.}
SCENES = {
  "lap": ("clean", "lag2", "lag3", "yaw_plus", "missing", "dual"),
  "ghost": ("clean", "restore", "linked"),
  "fork4": ("clean",),
  "fork6": ("clean", "anchor"),
  "detour": tuple(f for f in RESTORED if not f.endswith("_lag")),
}
DELAYED = {"lap": ("lag2", "dual_lag", "dual_long"), "ghost": ("lag2",),
           "detour": ("lag2", "late_lag", "flash_lag", "retry_lag")}


def methods(road: str, fault: str) -> tuple[str, ...]:
  primary = fault in SCENES.get(road, ())
  if fault in DELAYED.get(road, ()):
    return (*METHODS, "pair") if primary else ("reroute", "pair")
  return METHODS if primary else ()


@dataclass(frozen=True)
class Cue:
  kind: str
  side: str
  distance: float

  def zero(self) -> bool:
    return self.kind == "arrive" and self.distance <= .01


def display(raw: Cue | None, visited: bool, gps_gap: float) -> Cue | None:
  """Receiver-only veto; do not create instructions or change the underlying distance."""
  if raw is not None and raw.kind == "arrive" and raw.distance <= 5. and not (visited and gps_gap <= 5.):
    return None
  return raw


class Rejoin:
  """An unaligned independent fix must not directly redirect a request to the reported GPS street."""

  def __init__(self, max_age: int = 0):
    self.max_age = max_age
    self.route = None
    self.last = -1
    self.sample = -1
    self.history: dict[int, tuple[tuple[float, float], float]] = {}
    self.conflict: int | None = None
    self.count = 0

  def update(self, t: int, route, gps, evidence: ca.Trace | None, deviation: float, speed: float) -> bool:
    if route is None or route is not self.route or t != self.last + 1:
      self.conflict, self.count = None, 0
      self.history.clear()
    self.last, self.route = t, route
    self.history = {k: item for k, item in self.history.items() if 0 < t - k <= self.max_age}
    self.history[t] = gps, deviation
    if route is None or evidence is None or evidence.stamp not in self.history:
      self.conflict, self.count = None, 0
      return False
    k = evidence.stamp
    if k != self.sample + 1:
      self.conflict, self.count = None, 0
    self.sample = k
    at_capture, historical = self.history[k]
    x, y = evidence.points[-1]
    mismatch = hypot(at_capture[0] - x, at_capture[1] - y)
    if mismatch > 10.:
      self.conflict = k
    match = self.conflict is not None and k - self.conflict <= 10 and mismatch <= 5. and historical > 6.
    self.count = self.count + 1 if match else 0
    moved = hypot(at_capture[0] - gps[0], at_capture[1] - gps[1])
    return self.count >= 2 and deviation > 6. and moved <= speed * (t - k) + 3.


class Recovery(cm.Confirmed):
  """Isolated extra request. Keep all navd reroute checks and its existing request cooldown."""

  def __init__(self, sm, pm, params, anchor, max_age):
    super().__init__(sm, pm, params)
    self.anchor = anchor
    self.evidence: ca.Trace | None = None
    self.review = Rejoin(max_age)
    self.extra: list[int] = []

  def should_recompute(self):
    ordinary = super().should_recompute()
    t = self.sm.frame - 1
    route, idx = self.route, self.step_idx
    if (route is None or idx is None or self.visited_destination or self.last_position is None or
        any(step["distance"] for step in route[idx + 1:])):
      self.review = Rejoin(self.review.max_age)
      return ordinary
    point = local_meters(self.last_position, self.anchor)
    trigger = self.review.update(t, route, tuple(point), self.evidence, self.step_projection()[2], self.sm[EXTERNAL].speed)
    if not ordinary and trigger and self.recompute_hold <= 0:
      self.extra.append(t)
    return ordinary or trigger


def replacement(origin, goal) -> list[dict]:
  """Static routing fixture: add the next exit road and perpendicular connector to R43's graph."""
  x, y = local_meters(origin, cm.CENTER)
  u, v = local_meters(goal, cm.CENTER)
  length = hypot(u, v)
  ux, uy = u / length, v / length
  forward, left = x * ux + y * uy, y * ux - x * uy
  radial = forward * cos(ANGLE) + left * sin(ANGLE)
  cross = left * cos(ANGLE) - forward * sin(ANGLE)
  # A request on the ring still uses the ring graph. No trip, truth or restoration time in the lookup.
  on_branch = nc.RADIUS + 4. < radial < length / cos(ANGLE) - .05 and abs(cross) <= 1.
  on_link = abs(forward - length) <= 1. and 0. < left <= length * tan(ANGLE) + 1.
  if not on_link and not on_branch:
    return cm.replacement(origin, goal)
  corner = _point(float(u - length * tan(ANGLE) * uy), float(v + length * tan(ANGLE) * ux))
  turn = {"type": "turn", "modifier": "right"}
  steps = []
  if not on_link or (on_branch and abs(cross) < abs(forward - length)):
    step = {"geometry": {"type": "LineString"}, "maneuver": {"type": "depart"},
            "bannerInstructions": [{"primary": {**turn, "text": "Right at connector"}}]}
    cm.set_path(step, [origin, corner])
    steps.append(step)
    origin = corner
  street = {"geometry": {"type": "LineString"}, "maneuver": turn if steps else {"type": "depart"},
            "bannerInstructions": [{"primary": {"type": "arrive", "text": "Destination"}}]}
  cm.set_path(street, [origin, goal])
  return [*steps, street,
          {"distance": 0., "duration": 0., "geometry": {"type": "LineString", "coordinates": [goal, goal]},
           "maneuver": {"type": "arrive", "location": goal}, "bannerInstructions": []}]


class Service(cm.Service):
  def __init__(self, steps, unavailable: frozenset[int]):
    super().__init__(steps, 0)
    self.unavailable = unavailable

  def get(self, url, **kwargs):
    start, goal = [tuple(map(float, pair.split(","))) for pair in url.rsplit("/", 1)[1].split(";")]
    if goal != self.goal or kwargs["timeout"] != 10:
      raise RuntimeError("Unexpected request")
    i = len(self.calls)
    if i == 0:
      steps = self.steps
    elif i in self.unavailable:
      steps = []
    else:
      steps = replacement(start, goal)
    self.calls.append((self.tick, start, steps))
    payload = {"code": "Ok", "routes": [{"legs": [{"steps": steps}]}]} if steps else {"code": "NoRoute", "routes": []}
    return SimpleNamespace(status_code=200, raise_for_status=lambda: None, json=lambda: payload)


def station(trip: nc.Trip, t: float) -> float:
  return t * trip.speed - nc.APPROACH - trip.target - nc.CIRCUMFERENCE


def detour_pose(trip: nc.Trip, s: float):
  """Physical route for the fixture. s is measured from the second opportunity to exit."""
  if s < BEND:
    x, y, bearing = nc.pose(trip.target + nc.CIRCUMFERENCE + s, trip.target + int(nc.CIRCUMFERENCE) + 8)
    return (x, y, bearing) if trip.entry == "west" else (-x, -y, (bearing + 180.) % 360.)
  angle = pi + trip.target / nc.RADIUS + (pi if trip.entry == "east" else 0.)
  return (LENGTH * cos(angle) - (FINISH - s) * sin(angle),
          LENGTH * sin(angle) + (FINISH - s) * cos(angle), (180. - degrees(angle)) % 360.)


def fix(trip: nc.Trip, road: str, fault: str, t: int) -> Observation:
  obs = ca.fix(trip, road, fault, t)
  s = station(trip, t)
  restored = road == "detour" and (s >= RESTORED[fault] or (fault.startswith("flash") and 28. <= s < 36.))
  if restored or (fault.startswith("dual") and 32. <= s < (48. if fault == "dual_long" else 40.)):
    x, y, bearing = detour_pose(trip, s)
    return replace(obs, location=_point(x, y), bearing=bearing)
  return obs


def measured(trip: nc.Trip, road: str, fault: str, t: int) -> ca.Burst | None:
  source = "ghost" if road == "detour" or fault.startswith("dual") else road
  sensor = "lag2" if fault in DELAYED.get(road, ()) else "missing" if fault == "lost" else fault
  burst = ca.measured(trip, source, sensor, t)
  if burst is None or road != "detour":
    return burst
  # The branch is straight until it meets the connector. Modify just the first gyro increment after the corner.
  increments = list(burst.increments)
  for i, (d, yaw) in enumerate(increments):
    midpoint = (burst.stamp - 1) + (i + .5) / 10.
    if station(trip, midpoint - .1) < BEND <= station(trip, midpoint):
      increments[i] = (d, yaw - 90. - degrees(ANGLE))
  return replace(burst, increments=tuple(increments))


@dataclass
class Run:
  raw: list[Cue | None]
  cues: list[Cue | None]
  service: Service
  extra: list[int]
  visit: int | None
  remove: int | None


def replay(trip: nc.Trip, road: str, fault: str, method: str) -> Run:
  if (method not in methods(road, fault) or trip.layout != "close" or trip.side not in nc.SIDES
      or trip.entry not in nc.ENTRIES or trip.speed not in nc.SPEEDS):
    raise ValueError("Unsupported circle cue case")
  end = ceil((nc.APPROACH + trip.target + nc.CIRCUMFERENCE + (FINISH if road == "detour" else nc.STREET) + 36.) / trip.speed)
  failures = {"restore": frozenset({1}), "retry": frozenset({2}), "retry_lag": frozenset({2}), "down": frozenset(range(2, end + 1))}
  service = Service(cm.initial(trip, False), failures.get(fault, frozenset()))
  params = _Params(NavDestination={"longitude": service.goal[0], "latitude": service.goal[1]})
  sm = _Receiver()
  clock = SimpleNamespace(monotonic=lambda: sm.recv_time[EXTERNAL])
  packets: list[Cue | None] = []
  cues: list[Cue | None] = []

  def send(topic, message):
    if topic == "navInstruction":
      nav = message.navInstruction
      packets.append(Cue(nav.maneuverType, nav.maneuverModifier, float(nav.maneuverDistance)) if message.valid else None)

  pm = SimpleNamespace(send=send)
  anchor = fix(trip, road, fault, 0)
  motion, arrival = ca.Integrator(anchor.bearing), ca.Review(2)
  visit = remove = None
  with (patch.object(navd, "os", environ={"MAPBOX_TOKEN": "offline"}), patch.object(navd, "requests", service),
        patch.object(helpers, "time", clock), patch.object(navd, "cloudlog") as logger):
    if method in ("reroute", "pair"):
      engine = Recovery(sm, pm, params, anchor.location, 2 if method == "pair" else 0)
    else:
      engine = cm.Confirmed(sm, pm, params=params)
    for t in range(end + 1):
      obs = fix(trip, road, fault, t)
      sm.consume(obs)
      sm[EXTERNAL].speed = trip.speed + .2 * (-1) ** t
      service.tick = t
      burst = measured(trip, road, fault, t)
      evidence = motion.consume(burst) if burst is not None else None
      if isinstance(engine, Recovery):
        engine.evidence = evidence
      route, prior, count = engine.route, engine.visited_destination, len(service.calls)
      engine.update()
      if logger.exception.called or len(packets) != t + 1 or not service.calls:
        raise RuntimeError(f"Unexpected engine failure at {t}")
      raw = packets[-1]
      if len(service.calls) > count:
        _, origin, steps = service.calls[-1]
        if origin != obs.location or (steps and engine.route is not steps) or (not steps and (engine.route is not None or raw)):
          raise RuntimeError("Unexpected request position or response")
      goal = engine.requested_destination()
      if goal is None:
        if (remove is None and not prior) or raw is not None:
          raise RuntimeError("Unexpected destination removal or valid instruction after removal")
        if remove is None:
          remove = t
        cues.append(None)
        continue

      # Preserve R44's two-second delayed arrival check. Only the local consumer can suppress a cue.
      prior = prior and route is engine.route
      proposed = engine.visited_destination and not prior
      local_goal = tuple(local_meters(goal, anchor.location))
      gap = arrival.check(t, engine.route, local_goal, raw is not None and engine.nav_destination == goal and not prior, proposed, evidence)
      if not prior:
        engine.visited_destination = bool(gap is not None and gap <= navd.ARRIVAL_TOLERANCE)
      if engine.visited_destination and visit is None:
        visit = t
      cues.append(raw if method == "wait" else display(raw, engine.visited_destination, hypot(*local_meters(obs.location, goal))))
    extra = engine.extra if isinstance(engine, Recovery) else []
    if any(t not in {k for k, _, _ in service.calls} for t in extra):
      raise RuntimeError("Extra request not sent")
  return Run(packets, cues, service, extra, visit, remove)


def truth_gap(trip: nc.Trip, road: str, t: int) -> float:
  s = station(trip, t)
  if road == "detour" and s >= BEND:
    return abs(FINISH - s)
  return ca.current_gap(trip, "ghost" if road == "detour" else road, t)


def score(trip: nc.Trip, road: str, fault: str, method: str) -> dict:
  data = replay(trip, road, fault, method)
  calls = data.service.calls[1:]
  index = range(len(data.cues))
  finish = FINISH if road == "detour" else nc.STREET if road == "lap" else None
  s = [station(trip, t) for t in index]
  near = [t for t in index if finish is not None and abs(s[t] - finish) <= 5.]
  zeros = [t for t, cue in enumerate(data.cues) if cue and cue.zero()]
  bad = [t for t in zeros if finish is None or s[t] < finish - 5.]
  late = [t for t in zeros if finish is not None and s[t] > finish + 5.]
  good = [t for t in zeros if t in near]
  over = sum(truth_gap(trip, road, t) > 5. for t in bad)
  correct = [t for t in near if finish is not None and (cue := data.cues[t]) and cue.kind == "arrive"
             and abs(cue.distance - max(0., finish - s[t])) <= 3.]
  turn = [t for t in index if road == "detour" and 4. <= BEND - s[t] <= 16.]
  right = [t for t in turn if (cue := data.cues[t]) and cue.kind == "turn" and cue.side == "right" and abs(cue.distance - (BEND - s[t])) <= 3.]

  def approach_ok(t):
    cue = data.cues[t]
    if not cue:
      return False
    if s[t] < BEND:
      return cue.kind == "turn" and cue.side == "right" and abs(cue.distance - (BEND - s[t])) <= 3.
    return cue.kind == "arrive" and abs(cue.distance - (FINISH - s[t])) <= 3.

  # Require at least two consecutive correct updates after GPS is permanently restored, outside the arrival zone.
  check = [t for t in index if road == "detour" and RESTORED[fault] <= s[t] < FINISH - 5.]
  ready = next((b for a, b in pairwise(check) if approach_ok(a) and approach_ok(b)), None)
  first = zeros[0] if zeros else None
  off_turn = sum(cue is not None and cue.kind == "turn" and (road != "detour" or s[t] > BEND + 3.) for t, cue in enumerate(data.cues))
  return {"entry": trip.entry, "side": trip.side, "speed_mps": trip.speed, "road": road, "fault": fault, "method": method,
          "ticks": len(index), "requests": len(calls), "no_route": sum(not steps for _, _, steps in calls),
          "extra_s": data.extra[0] if data.extra else None, "extra": len(data.extra),
          "adopt_s": next((t for t, _, steps in calls[1:] if steps), None),
          "visit_s": data.visit, "remove_s": data.remove,
          "early_visit": int(data.visit is not None and (finish is None or s[data.visit] < finish - 5.)),
          "early_remove": int(data.remove is not None and (finish is None or s[data.remove] < finish - 5.)),
          "zero_s": first, "zero_gap_m": truth_gap(trip, road, first) if first is not None else None,
          "pre_bad": len(bad), "pre_far": over, "worst_m": max((truth_gap(trip, road, t) for t in bad), default=None),
          "post_bad": len(late), "near_zero": len(good), "near_n": len(near), "near_ok": len(correct),
          "near_blank": sum(data.cues[t] is None for t in near), "near_s": near[0] if near else None, "ok_s": correct[0] if correct else None,
          "turn_n": len(turn), "turn_ok": len(right), "turn_blank": sum(data.cues[t] is None for t in turn), "off_turn": off_turn,
          "restored_s": check[0] if check else None, "ready_s": ready,
          "masked": sum(raw is not None and cue is None for raw, cue in zip(data.raw, data.cues, strict=True))}


def cases():
  for entry, side, speed in product(nc.ENTRIES, nc.SIDES, nc.SPEEDS):
    for road, faults in SCENES.items():
      for fault in dict.fromkeys((*faults, *DELAYED.get(road, ()))):
        for method in methods(road, fault):
          yield score(nc.Trip(entry, side, "close", speed), road, fault, method)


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
