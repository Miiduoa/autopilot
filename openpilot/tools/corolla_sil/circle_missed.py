"""Isolated navd roundabout rerouting. Fixed GPS scripts, no network or vehicle outputs."""
import argparse
import csv
from itertools import product
from math import atan2, ceil, cos, hypot, pi, sin
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from openpilot.selfdrive.navigation import helpers, navd
from openpilot.selfdrive.navigation.route import along_path, cumulative_distance, local_meters
from openpilot.tools.corolla_sil import nav_circle as nc
from openpilot.tools.corolla_sil.junction_nav import _point
from openpilot.tools.corolla_sil.navigation_arrival import Observation, _Receiver
from openpilot.tools.corolla_sil.navigation_gap import EXTERNAL, _Params

CENTER = _point(0.)
MISSES = ("miss", "miss_noise", "miss_gap", "miss_shift", "retry", "down", "ghost")
FOLLOWS = ("follow", "noise", "shift", "shadow", "shadow_down", "long_shadow", "long_shadow_down")
SCENES = MISSES + FOLLOWS


class Divergence(navd.RouteEngine):
  """Desktop comparator. Preserve the base decision, cooldown and stale GPS handling."""
  required = 2

  def __init__(self, sm, pm, params):
    super().__init__(sm, pm, params)
    self.last_route = None
    self.previous_leg = None
    self.frame = -1
    self.near = False
    self.streak = 0

  def should_recompute(self):
    ordinary = super().should_recompute()
    leg = self.step_idx
    if self.route is not self.last_route or leg != self.previous_leg or self.sm.frame != self.frame + 1:
      self.near, self.streak = False, 0
    self.last_route, self.previous_leg, self.frame = self.route, leg, self.sm.frame
    if (leg is None or self.route is None or self.route_geometry is None or leg + 1 >= len(self.route) or
        self.route[leg + 1].get("maneuver", {}).get("type") != nc.EXIT):
      return ordinary
    current, outgoing = self.route_geometry[leg:leg + 2]
    if hypot(*local_meters(current[-1], self.last_position)) <= 5.:
      self.near = True
    along, off = along_path(outgoing, self.last_position)
    self.streak = self.streak + 1 if self.near and along < 4. and off > 6. else 0
    return ordinary or self.streak >= self.required


class Confirmed(Divergence):
  """Follow-up to false requests after short GPS position errors."""
  required = 3


ARMS = {"original": navd.RouteEngine, "diverge": Divergence, "confirm": Confirmed}


def set_path(step, points):
  step["geometry"]["coordinates"] = points
  step["maneuver"]["location"] = points[0]
  length = float(cumulative_distance(np.array(points))[-1])
  step["distance"] = length
  step["duration"] = length / 4.
  step["bannerInstructions"][0]["distanceAlongGeometry"] = length


def initial(trip: nc.Trip, shifted: bool) -> list[dict]:
  steps = nc.route(trip, False)
  if shifted:
    # Move the mapped turn 12 m earlier, keeping the requested destination fixed.
    arc = steps[1]["geometry"]["coordinates"][:-12]
    goal = steps[-1]["maneuver"]["location"]
    set_path(steps[1], arc)
    set_path(steps[2], [arc[-1], goal])
  return steps


def replacement(origin, goal) -> list[dict]:
  """A tiny static road graph. Snap only to its ring or the chosen exit road.

  The next trip around the ring is computed from request coordinates alone.
  No simulator time, branch taken, trajectory, speed or fault flag enters here.
  """
  x, y = local_meters(origin, CENTER)
  u, v = local_meters(goal, CENTER)
  angle, target = atan2(y, x), atan2(v, u)
  radial = x * cos(target) + y * sin(target) - nc.RADIUS
  offset = abs(y * cos(target) - x * sin(target))
  arc = ((target - angle) % (2. * pi)) * nc.RADIUS
  direct = -1. <= radial < nc.STREET and offset <= 3.
  if not direct and (abs(hypot(x, y) - nc.RADIUS) > 3. or arc < 1e-6):
    return []
  steps = []
  if not direct:
    samples = np.linspace(angle, angle + arc / nc.RADIUS, ceil(arc) + 1)
    points = [_point(nc.RADIUS * cos(a), nc.RADIUS * sin(a)) for a in samples]
    step = {"geometry": {"type": "LineString"}, "maneuver": {"type": "depart"},
            "bannerInstructions": [{"primary": {"type": nc.EXIT, "modifier": "right", "text": "Exit road"}}]}
    set_path(step, points)
    steps.append(step)
    origin = points[-1]
  maneuver = {"type": "depart"} if direct else {"type": nc.EXIT, "modifier": "right"}
  street = {"geometry": {"type": "LineString"}, "maneuver": maneuver,
            "bannerInstructions": [{"primary": {"type": "arrive", "text": "Destination"}}]}
  set_path(street, [origin, goal])
  steps.append(street)
  steps.append({"distance": 0., "duration": 0., "geometry": {"type": "LineString", "coordinates": [goal, goal]},
                "maneuver": {"type": "arrive", "location": goal}, "bannerInstructions": []})
  return steps


class Service:
  exceptions = navd.requests.exceptions

  def __init__(self, steps: list[dict], failures: int):
    self.steps = steps
    self.goal = steps[-1]["maneuver"]["location"]
    self.failures = failures  # negative: all subsequent calls return NoRoute
    self.tick = 0
    self.calls: list[tuple[int, tuple, list[dict]]] = []

  def get(self, url, **kwargs):
    start, goal = [tuple(map(float, pair.split(","))) for pair in url.rsplit("/", 1)[1].split(";")]
    if goal != self.goal or kwargs["timeout"] != 10:
      raise RuntimeError("Unexpected request")
    if not self.calls:
      steps = self.steps
    elif self.failures < 0 or len(self.calls) <= self.failures:
      steps = []
    else:
      steps = replacement(start, goal)
    self.calls.append((self.tick, start, steps))
    payload = {"code": "Ok", "routes": [{"legs": [{"steps": steps}]}]} if steps else {"code": "NoRoute", "routes": []}
    return SimpleNamespace(status_code=200, raise_for_status=lambda: None, json=lambda: payload)


def sample(trip: nc.Trip, scene: str, tick: int) -> tuple[Observation, bool]:
  """A scripted reported position. Ground truth for the ghost branch is deliberately different."""
  s = tick * trip.speed - nc.APPROACH
  past = s - trip.target
  if scene in MISSES and past <= nc.CIRCUMFERENCE:
    x, y, bearing = trip.position(s, miss=True)
  elif scene in MISSES:
    x, y, bearing = trip.position(s - nc.CIRCUMFERENCE)
  elif "shadow" in scene and 0. < past <= (21. if scene.startswith("long") else 13.):
    x, y, bearing = trip.position(s, miss=True)
  else:
    x, y, bearing = trip.position(s)
  if scene in ("noise", "miss_noise"):
    x += 1.5 * sin(1.7 * tick)
    y += 1.5 * cos(2.1 * tick)
  lost = scene == "miss_gap" and abs(past) <= 6.
  return Observation(tick, tick, EXTERNAL, _point(x, y), bearing), lost


def closest(scene: str, past: float) -> float:
  """Continuous minimum physical gap to destination through this tick, in the local plane.

  Before reaching the second junction the goal is at least STREET meters from
  the ring. On the wrong radial road clamp the projection of the goal onto the
  portion actually traveled. Only used after navigation replay.
  """
  turn = nc.CIRCUMFERENCE if scene in MISSES else 0.
  if scene != "ghost":
    return max(0., nc.STREET - max(0., past - turn))
  if past < turn + 8.:
    return nc.STREET
  radius = nc.RADIUS + nc.STREET
  offset = 8. / nc.RADIUS
  extent = nc.RADIUS + past - turn - 8.
  near = min(extent, max(nc.RADIUS, radius * cos(offset)))
  return min(nc.STREET, hypot(radius * cos(offset) - near, radius * sin(offset)))


def replay(trip: nc.Trip, scene: str, arm: str) -> dict:
  if (scene not in SCENES or arm not in ARMS or trip.entry not in nc.ENTRIES or trip.speed not in nc.SPEEDS or
      trip.side not in nc.SIDES or trip.layout not in nc.LAYOUTS or (scene == "ghost" and trip.layout != "close")):
    raise ValueError("Unknown experiment")
  steps = initial(trip, scene in ("shift", "miss_shift"))
  service = Service(steps, -1 if scene.endswith("down") else int(scene == "retry"))
  params = _Params(NavDestination={"longitude": service.goal[0], "latitude": service.goal[1]})
  sm = _Receiver()
  clock = SimpleNamespace(monotonic=lambda: sm.recv_time[EXTERNAL])
  packets, publications = [], []

  def send(topic, msg):
    if topic == "navInstruction":
      banner = msg.navInstruction
      packets.append((banner.maneuverType, float(banner.maneuverDistance)) if msg.valid else None)
    elif topic == "navRoute":
      publications.append(len(msg.navRoute.coordinates))

  pm = SimpleNamespace(send=send)
  missed = scene in MISSES
  arc = nc.CIRCUMFERENCE if missed else 0.
  start = nc.APPROACH + trip.target
  end = ceil((start + arc + nc.STREET + (36. if scene == "ghost" else 0.)) / trip.speed)
  ready = visited = removed = accepted = None
  with (patch.object(navd, "os", environ={"MAPBOX_TOKEN": "offline"}), patch.object(navd, "requests", service),
        patch.object(helpers, "time", clock), patch.object(navd, "cloudlog") as logger):
    engine = ARMS[arm](sm, pm, params=params)
    for tick in range(end + 1):
      obs, gap = sample(trip, scene, tick)
      sm.consume(obs)
      sm[EXTERNAL].hasFix = not gap
      sm[EXTERNAL].speed = trip.speed + .2 * (-1) ** tick
      service.tick = tick
      before = len(service.calls)
      publications.clear()
      engine.update()
      if logger.exception.called or len(packets) != tick + 1 or not service.calls or (gap and packets[-1] is not None):
        raise RuntimeError("Unexpected navigation update")
      if len(service.calls) > before:
        _, origin, route = service.calls[-1]
        if origin != obs.location or gap:
          raise RuntimeError("Request did not use this fix")
        if route:
          count = sum(len(step["geometry"]["coordinates"]) for step in route)
          if engine.route is not route or publications != [count]:
            raise RuntimeError("Route was not adopted and republished")
          if before and accepted is None:
            accepted = tick
        elif engine.route is not None or packets[-1] is not None or (publications and publications != [0]):
          raise RuntimeError("Stale guidance after NoRoute")
      if accepted is not None and ready is None and engine.route is not None and packets[-1] is not None:
        ready = tick
      if engine.visited_destination and visited is None:
        visited = tick
      if "NavDestination" not in params:
        removed = tick
        break

  # No reference distances or scenario-derived eligibility enter the engine or replacement rule.
  def past(t):
    return t * trip.speed - start

  requests = service.calls[1:]
  ring = [(msg, arc - past(t)) for t, msg in enumerate(packets) if 0. < past(t) <= arc - 8.]
  good = sum(bool(msg and msg[0] == nc.EXIT and abs(msg[1] - remain) <= 3.) for msg, remain in ring)
  blank = sum(msg is None for msg, _ in ring)
  departure = [msg for t, msg in enumerate(packets) if 12. <= past(t) - arc <= nc.STREET and scene != "ghost"]
  bad_depart = sum(msg is None or msg[0] != "arrive" for msg in departure)
  gate = trip.gate(trip.target + arc)
  final_msg = packets[gate]
  final_error = final_msg[1] - (arc - past(gate)) if final_msg and final_msg[0] == nc.EXIT else None
  peak = None
  if scene == "miss":
    path = np.asarray(steps[1]["geometry"]["coordinates"])
    peak = max(along_path(path, sample(trip, scene, t)[0].location)[1] for t in range(len(packets)) if 0. < past(t) <= nc.CIRCUMFERENCE - trip.target)
  visit_gap = closest(scene, past(visited)) if visited is not None else None
  return {"entry": trip.entry, "side": trip.side, "layout": trip.layout, "speed_mps": trip.speed, "scene": scene, "arm": arm,
          "peak_m": peak, "request_s": requests[0][0] if requests else None, "requests": len(requests),
          "retry_s": requests[1][0] if len(requests) > 1 else None, "no_route": sum(not route for _, _, route in requests),
          "adopt_s": accepted, "ready_s": ready, "ring_ticks": len(ring), "ring_blank": blank, "ring_wrong": len(ring) - good - blank,
          "gate_err_m": final_error, "exit_ticks": len(departure), "exit_bad": bad_depart, "visit_s": visited, "visit_gap_m": visit_gap,
          "false_visit": int(visit_gap is not None and visit_gap > 5.), "remove_s": removed,
          "false_remove": int(removed is not None and closest(scene, past(removed)) > 5.), "end_s": len(packets) - 1}


def cases():
  for entry, side, layout, speed, scene, arm in product(nc.ENTRIES, nc.SIDES, nc.LAYOUTS, nc.SPEEDS, SCENES, ARMS):
    if scene == "ghost" and layout != "close":
      continue  # The adjacent branch 8 m later exists only in this map.
    yield replay(nc.Trip(entry, side, layout, speed), scene, arm)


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
