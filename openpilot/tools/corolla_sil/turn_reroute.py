"""Offline navd replacement of a route after deliberately bypassing the first turn.

The test driver follows delivered messages. The synthetic map service sees only
request coordinates and its scheduled fault. No vehicle or online map access.
"""
import argparse
from dataclasses import dataclass
from itertools import pairwise, product
from math import atan2, degrees, floor, hypot
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from openpilot.selfdrive.navigation import helpers, navd
from openpilot.selfdrive.navigation.route import along_path, local_meters
from openpilot.tools.corolla_sil import turn_fault as tf
from openpilot.tools.corolla_sil.junction_nav import _point
from openpilot.tools.corolla_sil.navigation_arrival import Observation, _Receiver
from openpilot.tools.corolla_sil.navigation_gap import EXTERNAL
from openpilot.tools.corolla_sil.road_eval import write

FIRST, GAP, LAST, LEAD = 40., 36., 50., 9.
FAULTS = ("follow", "detour", "slow", "empty", "offline", "invalid", "replay", "wrong_goal", "wrong_banner", "offset", "changed", "shifted", "retry_late")


def agrees(steps, geometry, origin, destination, *, geometry_check: bool = False) -> bool:
  """Ignore zero-length arrival markers, compare actual driving endpoints."""
  driving = [(step, path) for step, path in zip(steps, geometry, strict=True) if step["distance"] > 0.]
  if not driving or hypot(*local_meters(driving[-1][1][-1], destination)) > 10.:
    return False
  if not geometry_check:
    return hypot(*local_meters(driving[0][1][0], origin)) <= 10.
  if along_path(driving[0][1], origin)[1] > 10.:
    return False
  for (step, before), (_, after) in pairwise(driving):
    if hypot(*local_meters(before[-1], after[0])) > 1.:
      return False
    x, y = local_meters(before[-1], before[-2])
    u, v = local_meters(after[1], after[0])
    if min(hypot(x, y), hypot(u, v)) < 1e-3:
      continue
    angle = degrees(atan2(x * v - y * u, x * u + y * v))
    if 60. <= abs(angle) <= 120.:
      wrong = "right" if angle > 0. else "left"
      for banner in step["bannerInstructions"]:
        primary = banner.get("primary", {})
        if primary.get("type") == "turn" and primary.get("modifier") == wrong:
          return False
  return True


class Retry(navd.RouteEngine):
  """Only the first consecutive failure earns an earlier second attempt."""
  check_endpoints = False
  geometry_check = False

  def __init__(self, sm, pm, params):
    super().__init__(sm, pm, params)
    self.failed = False
    self.rejected = 0

  def calculate_route(self, destination):
    super().calculate_route(destination)
    if (self.check_endpoints and self.route is not None
        and not agrees(self.route, self.route_geometry, self.last_position, destination, geometry_check=self.geometry_check)):
      self.clear_route()
      self.rejected += 1
    if self.route is None and not self.failed:
      self.recompute_hold = 2
    self.failed = self.route is None


class Checked(Retry):
  check_endpoints = True


class Geometry(Checked):
  """Exploratory follow-up. Check the first leg and signed turn geometry."""
  geometry_check = True


ARMS = {"original": navd.RouteEngine, "retry": Retry, "checked": Checked, "geometry": Geometry}


def opposite(side: str) -> str:
  return {"left": "right", "right": "left"}[side]


@dataclass(frozen=True)
class Trip:
  side: str
  detour: float
  speed: float

  def __post_init__(self):
    if self.side not in ("left", "right") or self.detour not in (90., 108., 132.) or self.speed not in (3., 4.):
      raise ValueError("Unsupported synthetic route")

  def goal(self, side: str):
    return _point(self.detour + LAST, GAP if side == "left" else -GAP)

  def gates(self, corner: float) -> tuple[float, float]:
    start = corner - LEAD
    return start / self.speed, (start + GAP - 2. * tf.RADIUS + tf.ARC) / self.speed

  def end_tick(self) -> int:
    return floor((self.detour + LAST + GAP - 4. * tf.RADIUS + 2. * tf.ARC) / self.speed)


def position(s: float, corner: float, first: str, second: str) -> tf.Pose:
  """There is a second junction on either side. Through means no later turn."""
  tangent = corner - tf.RADIUS
  if first == "through" or s <= tangent:
    return tf.Pose(s, 0., 0.)
  entry = tf.Pose(tangent, 0., 0.)
  leg = GAP - 2. * tf.RADIUS + tf.ARC
  if second == "through" or s <= tangent + leg:
    return tf.arc(entry, s - tangent, first)
  return tf.arc(tf.arc(entry, leg, first), s - tangent - leg, second)


def route(trip: Trip, origin: float, corner: float, side: str, flip: bool = False) -> list[dict]:
  """Three nonzero legs. The first banner on the approach refers to the next turn."""
  y = GAP if side == "left" else -GAP
  points = [_point(origin), _point(corner), _point(corner, y), trip.goal(side)]
  directions = [opposite(side) if flip else side, opposite(side)]
  steps = []
  for i, length in enumerate((corner - origin, GAP, trip.detour + LAST - corner)):
    primary = {"type": "arrive"} if i == 2 else {"type": "turn", "modifier": directions[i]}
    steps.append({"distance": length, "duration": length / trip.speed, "geometry": {"type": "LineString", "coordinates": points[i:i + 2]},
                  "bannerInstructions": [{"distanceAlongGeometry": length, "primary": primary}]})
  steps.append({"distance": 0., "duration": 0., "geometry": {"type": "LineString", "coordinates": [points[-1], points[-1]]},
                "bannerInstructions": []})
  return steps


class Service:
  """A synchronous substitute for requests.get. The repeated request must use its new origin."""
  exceptions = navd.requests.exceptions

  def __init__(self, trip: Trip, fault: str):
    self.trip, self.fault = trip, fault
    self.time = 0.
    self.calls: list[tuple[float, float, str]] = []
    self.coordinates = []
    self.params = tf._Params()
    self.select(trip.side)

  def select(self, side: str):
    self.side = side
    lon, lat = self.trip.goal(side)
    self.params["NavDestination"] = {"longitude": lon, "latitude": lat}

  def get(self, url, **kwargs):
    start, goal = [tuple(map(float, pair.split(","))) for pair in url.rsplit("/", 1)[1].split(";")]
    if goal != self.trip.goal(self.side) or kwargs["timeout"] != 10:
      raise ValueError("Unexpected destination or request")
    x, y = map(float, local_meters(start, _point(0.)))
    dispatch = self.time
    tag = "detour"
    if not self.calls:
      tag = "initial"
    elif len(self.calls) == 1 or self.fault in ("offline", "offset"):
      tag = self.fault
    if self.calls and (abs(y) > .01 or x >= self.trip.detour - tf.RADIUS):
      tag = "past"  # no invented catch-up path after the branch
    if tag in ("initial", "replay"):
      steps = route(self.trip, 0., FIRST, self.trip.side)
    elif tag in ("empty", "offline", "past", "retry_late"):
      steps = []
    else:
      side = opposite(self.side) if tag == "wrong_goal" else self.side
      corner = self.trip.detour + (12. if tag == "shifted" else 0.)
      steps = route(self.trip, x - (12. if tag == "offset" else 0.), corner, side, tag == "wrong_banner")
      if tag == "slow":
        self.time += 2.2
      if self.fault == "retry_late" and len(self.calls) == 2:
        self.time += .1
      if tag == "invalid":
        steps[1]["distance"] = -1.
      if tag == "changed":
        self.select(opposite(self.side))
    self.calls.append((dispatch, self.time, tag))
    self.coordinates = [xy for step in steps for xy in step["geometry"]["coordinates"]]
    payload = {"code": "Ok", "routes": [{"legs": [{"steps": steps}]}]} if steps else {"code": "NoRoute", "routes": []}
    return SimpleNamespace(status_code=200, raise_for_status=lambda: None, json=lambda: payload)


def latest(packets: list, gate: float):
  """A delayed response is not visible before the message was sent."""
  return next(msg for when, msg in reversed(packets) if when <= gate)


def run(trip: Trip, fault: str, arm: str) -> dict:
  if fault not in FAULTS or arm not in ARMS:
    raise ValueError("Unexpected routing fault or arm")
  service = Service(trip, fault)
  sm = _Receiver()
  packets, routes = [], []

  def send(name, msg):
    if name == "navInstruction":
      packets.append((service.time, msg))
    elif name == "navRoute":
      observed = [(p.longitude, p.latitude) for p in msg.navRoute.coordinates]
      if observed and not np.allclose(observed, service.coordinates, rtol=0., atol=1e-5):
        raise RuntimeError("Published geometry differs from the response")
      routes.append("published" if observed else "cleared")

  pm = SimpleNamespace(send=send)
  clock = SimpleNamespace(monotonic=lambda: 100. + service.time)
  bypass = fault != "follow"
  corner = trip.detour if bypass else FIRST
  gate1, gate2 = trip.gates(corner)
  first = second = "through"
  first_banner = second_banner = reply_route = reply_banner = first_distance = None
  ready = None
  skipped = 0
  with (patch.object(navd, "os", environ={"MAPBOX_TOKEN": "offline"}), patch.object(navd, "requests", service),
        patch.object(helpers, "time", clock), patch.object(navd, "cloudlog") as logger):
    engine = ARMS[arm](sm, pm, params=service.params)
    for t in range(trip.end_tick() + 1):
      state = position(t * trip.speed, corner, first, second)
      if t >= service.time:
        service.time = float(t)
        obs = Observation(t, t, EXTERNAL, _point(state.x, state.y), (90. - degrees(state.yaw)) % 360.)
        sm.consume(obs)
        routes.clear()
        old, n = len(service.calls), len(packets)
        engine.update()
        if len(packets) != n + 1 or "NavDestination" not in service.params:
          raise RuntimeError("Unexpected packet count or cleared destination")
        if old > 0 and len(service.calls) > old:
          _, returned, tag = service.calls[-1]
          if old == 1:
            reply_route = routes[0] if routes else "none"
            reply_banner = tf.choose(packets[-1][1])[1]
          if ready is None and routes == ["published"] and tag in ("detour", "slow", "offset"):
            ready = returned
      else:
        skipped += 1  # synchronous request blocked navd, motion and gates still advance

      if t == floor(trip.gates(FIRST)[0]) and tf.choose(latest(packets, trip.gates(FIRST)[0]))[0] != trip.side:
        raise RuntimeError("Missing original recommendation at the first junction")
      if t == floor(gate1):
        first, first_banner, first_distance = tf.choose(latest(packets, gate1))
      if t == floor(gate2) and first != "through":
        second, second_banner, _ = tf.choose(latest(packets, gate2))
    if logger.exception.call_count != int(fault == "invalid") or any(c.args != ("failed to get route",) for c in logger.exception.call_args_list):
      raise RuntimeError("Unexpected navigation failure")
    if bypass != (len(service.calls) > 1):
      raise RuntimeError("Unexpected detour request")

  x_goal = trip.detour + LAST
  y_goal = GAP if service.side == "left" else -GAP
  gap = hypot(state.x - x_goal, state.y - y_goal)
  start, finish, _ = service.calls[1] if bypass else (None, None, None)
  return {"side": trip.side, "detour_m": trip.detour, "speed_mps": trip.speed, "fault": fault, "arm": arm, "goal_side": service.side,
          "request_s": start, "response_s": finish, "reply_route": reply_route, "reply_banner": reply_banner, "usable_route_s": ready,
          "skipped": skipped, "gate1_s": gate1, "banner1": first_banner, "distance1_m": first_distance, "choice1": first,
          "gate2_s": gate2, "banner2": second_banner,
          "choice2": second if second_banner is not None else None, "reroutes": len(service.calls) - 1, "rejected": getattr(engine, "rejected", 0),
          "end_s": trip.end_tick(), "goal_m": gap, "within5": gap <= 5., "visited": engine.visited_destination}


def cases():
  for side, detour, speed, fault, arm in product(("left", "right"), (90., 108., 132.), (3., 4.), FAULTS, ARMS):
    yield run(Trip(side, detour, speed), fault, arm)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  write(args.csv, list(cases()))


if __name__ == "__main__":
  main()
