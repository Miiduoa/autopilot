"""Closed-loop branch choices with offline navd on a pair of opposite turns.

The virtual traveler follows idealized arcs. Only the displayed message chooses
a branch. Neither the navigation engine nor its desktop variant sees the
synthetic ground truth, scheduled faults or future motion. No vehicle interface.
"""
import argparse
from dataclasses import dataclass
from itertools import product
from math import atan2, cos, degrees, floor, hypot, pi, sin
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from openpilot.selfdrive.navigation import helpers, navd
from openpilot.selfdrive.navigation.route import along_path, local_meters
from openpilot.tools.corolla_sil.junction_nav import _point
from openpilot.tools.corolla_sil.navigation_arrival import Observation, _Receiver
from openpilot.tools.corolla_sil.navigation_gap import EXTERNAL
from openpilot.tools.corolla_sil.road_eval import write

RADIUS, LAST = 5., 80.
LEADS = (9., 6.)
ARC = RADIUS * pi / 2.
FAULTS = ("normal", "recover", "bearing", "dark", "miss", "ghost", "ghost_gap")


class HeadingEngine(navd.RouteEngine):
  """Desktop experiment. Allow an earlier transition only between two upcoming turns."""
  def step_projection(self) -> tuple[int, float, float, float | None]:
    original = super().step_projection()
    index, progress, deviation, pending = original
    assert self.route is not None and self.route_geometry is not None
    if (index != self.step_idx or pending is not None or self.last_bearing is None or index + 2 >= len(self.route)
        or self.route[index]["distance"] - progress > 8. or self.route[index + 2]["distance"] <= 0.):
      return original
    next_path = self.route_geometry[index + 1]
    east, north = local_meters(next_path[1], next_path[0])
    if hypot(east, north) < 1e-3:
      return original
    bearing = degrees(atan2(east, north))
    error = abs((bearing - self.last_bearing + 180.) % 360. - 180.)
    along, lateral = along_path(next_path, self.last_position)
    if along >= 3. and lateral <= 1.5 and lateral < deviation and error <= 20.:
      return index + 1, along, lateral, None
    return original


class CheckedEngine(HeadingEngine):
  """A large jump from the preceding usable fix vetoes only early advancement.

  navd clears previous_fix when a fix is missing. This check deliberately
  cannot test the first position on recovery against an uninterrupted fix.
  """
  def step_projection(self) -> tuple[int, float, float, float | None]:
    if self.previous_fix is not None and hypot(*local_meters(self.last_position, self.previous_fix)) > 8.:
      return navd.RouteEngine.step_projection(self)
    return super().step_projection()


ARMS = {"original": navd.RouteEngine, "heading": HeadingEngine, "checked": CheckedEngine}


@dataclass(frozen=True)
class Layout:
  side: str
  approach: float
  gap: float
  speed: float

  def __post_init__(self):
    if self.side not in ("left", "right") or self.approach not in (40., 41.5) or self.gap not in (14., 16., 20., 26.) or self.speed not in (3., 4.):
      raise ValueError("Expected a predefined synthetic two-turn layout")

  @property
  def sign(self):
    return 1 if self.side == "left" else -1

  @property
  def other(self):
    return "right" if self.side == "left" else "left"

  def gates(self, lead: float = 9.) -> tuple[float, float]:
    """Actual decision times on the nominal path, before the circular arcs."""
    if lead not in LEADS:
      raise ValueError("Unexpected branch decision distance")
    a = self.approach - lead
    return a / self.speed, (a + self.gap - 2. * RADIUS + ARC) / self.speed

  def deviation(self, x: float, y: float) -> float:
    """Independent minimum distance to all three finite straight map segments."""
    a, g, h = self.approach, self.gap, y * self.sign
    return min(hypot(max(-x, x - a, 0.), h), hypot(x - a, max(-h, h - g, 0.)), hypot(max(a - x, x - a - LAST, 0.), h - g))


@dataclass(frozen=True)
class Pose:
  x: float
  y: float
  yaw: float  # counterclockwise radians from east


def arc(start: Pose, distance: float, turn: str) -> Pose:
  """One constant-radius 90-degree arc followed by the outgoing tangent."""
  if turn not in ("left", "right") or distance < 0.:
    raise ValueError("Expected a turn and nonnegative travel")
  sign = 1 if turn == "left" else -1
  angle = min(pi / 2., distance / RADIUS)
  yaw = start.yaw + sign * angle
  dx, dy = RADIUS * sin(angle), sign * RADIUS * (1. - cos(angle))
  tail = max(0., distance - ARC)
  return Pose(start.x + dx * cos(start.yaw) - dy * sin(start.yaw) + tail * cos(yaw),
              start.y + dx * sin(start.yaw) + dy * cos(start.yaw) + tail * sin(yaw), yaw)


def pose(layout: Layout, distance: float, first: str, second: str) -> Pose:
  """There is a second intersection only on the intended side of the first junction."""
  tangent = layout.approach - RADIUS
  if distance <= tangent or first == "through":
    return Pose(distance, 0., 0.)
  start = Pose(tangent, 0., 0.)
  moved = distance - tangent
  until_next = ARC + layout.gap - 2. * RADIUS
  if first != layout.side or second == "through" or moved <= until_next:
    return arc(start, moved, first)
  return arc(arc(start, until_next, first), moved - until_next, second)


def sample(layout: Layout, fault: str, second: int, state: Pose) -> Observation | None:
  """Freeze faults on the original 9 m clocks even in the later-decision control."""
  first_tick, next_tick = map(floor, layout.gates())
  if ((fault in ("recover", "bearing") and second in (next_tick - 2, next_tick - 1))
      or (fault == "dark" and second in (next_tick - 1, next_tick))
      or (fault == "ghost_gap" and second in (first_tick - 2, first_tick - 1))
      or (fault == "miss" and second == first_tick)):
    return None
  x, y, yaw = state.x, state.y, state.yaw
  if fault == "bearing" and second == next_tick:
    yaw -= layout.sign * pi / 4.
  if fault in ("ghost", "ghost_gap") and second == first_tick:
    x += 11.
    y += 4. * layout.sign
    yaw += layout.sign * pi / 2.
  return Observation(second, second, EXTERNAL, _point(x, y), (90. - degrees(yaw)) % 360.)


def fixture(layout: Layout) -> tuple[list[dict], tuple[float, float]]:
  """Offline Directions shape. Step banners announce the next maneuver."""
  a, y = layout.approach, layout.sign * layout.gap
  points = [_point(0.), _point(a), _point(a, y), _point(a + LAST, y)]
  steps = []
  for i, length in enumerate((a, layout.gap, LAST)):
    primary = {"type": "arrive"} if i == 2 else {"type": "turn", "modifier": (layout.side if i == 0 else layout.other)}
    steps.append({"geometry": {"type": "LineString", "coordinates": points[i:i + 2]}, "distance": length, "duration": length / layout.speed,
                  "bannerInstructions": [{"distanceAlongGeometry": length, "primary": primary}]})
  goal = points[-1]
  steps.append({"geometry": {"type": "LineString", "coordinates": [goal, goal]}, "distance": 0., "duration": 0., "bannerInstructions": []})
  return steps, goal


class _Params(dict):
  def remove(self, key):
    del self[key]


def choose(packet) -> tuple[str, str, float | None]:
  """An invalid, distant or non-turn banner never authorizes a turn in this fixture."""
  if not packet.valid:
    return "through", "invalid", None
  msg = packet.navInstruction
  distance = float(msg.maneuverDistance)
  turn = msg.maneuverModifier if msg.maneuverType == "turn" else "other"
  return (turn if turn in ("left", "right") and 0. <= distance <= 15. else "through"), turn, distance


def run(layout: Layout, fault: str, arm: str, lead: float = 9.) -> dict:
  if fault not in FAULTS or arm not in ARMS:
    raise ValueError("Unknown fault or navigation arm")
  steps, (lon, lat) = fixture(layout)
  params = _Params(NavDestination={"longitude": lon, "latitude": lat})
  sm = _Receiver()
  messages, requests = [], []
  pm = SimpleNamespace(send=lambda name, packet: messages.append(packet) if name == "navInstruction" else None)
  clock = SimpleNamespace(monotonic=lambda: 100. + t)

  def get(url, **kwargs):
    requests.append(t)
    payload = {"code": "Ok", "routes": [{"legs": [{"steps": steps}]}]} if len(requests) == 1 else {"code": "NoRoute", "routes": []}
    return SimpleNamespace(status_code=200, raise_for_status=lambda: None, json=lambda: payload)

  gates = layout.gates(lead)
  first_tick, next_tick = map(floor, gates)
  end_tick = floor(layout.gates()[1]) + 20
  first, second = "through", "through"
  first_banner = second_banner = first_range = second_range = None
  first_off = second_shown = None
  invalid = 0
  with (patch.object(navd, "os", environ={"MAPBOX_TOKEN": "offline"}), patch.object(navd, "requests", SimpleNamespace(get=get)),
        patch.object(helpers, "time", clock), patch.object(navd, "cloudlog") as logger):
    engine = ARMS[arm](sm, pm, params=params)
    for t in range(end_tick + 1):
      state = pose(layout, layout.speed * t, first, second)
      if first_off is None and layout.deviation(state.x, state.y) > 25.:
        first_off = t
      obs = sample(layout, fault, t, state)
      if obs is None:
        sm.valid = {"gpsLocation": False, EXTERNAL: False}
      else:
        sm.consume(obs)
      messages.clear()
      engine.update()
      if logger.exception.called or len(messages) != 1 or "NavDestination" not in params:
        raise RuntimeError("Navigation error, missing packet or unexpected destination removal")
      packet = messages[0]
      if not packet.valid:
        invalid += 1
      branch, banner, distance = choose(packet)
      if t == 0 and (requests != [0] or banner != layout.side):
        raise RuntimeError("Initial route not accepted")
      if banner == layout.other and second_shown is None:
        second_shown = t

      # The next update strictly follows the corresponding gate. The message
      # just published is the latest one available at the real-valued gate.
      if t == first_tick:
        first, first_banner, first_range = branch, banner, distance
      if t == next_tick and first == layout.side:
        second, second_banner, second_range = branch, banner, distance

  if first != layout.side:
    result = "first_through" if first == "through" else "first_opposite"
  elif second != layout.other:
    result = "second_through" if second == "through" else "second_opposite"
  else:
    result = "both"
  return {"side": layout.side, "approach_m": layout.approach, "gap_m": layout.gap, "speed_mps": layout.speed,
          "fault": fault, "lead_m": lead, "arm": arm, "first_gate_s": gates[0], "second_gate_s": gates[1],
          "first_banner": first_banner, "first_m": first_range, "first": first, "second_banner": second_banner,
          "second_m": second_range, "second": None if second_banner is None else second, "outcome": result,
          "second_shown_s": second_shown, "invalid_ticks": invalid, "first_off_s": first_off,
          "reroute_s": requests[1] if len(requests) > 1 else None, "reroutes": len(requests) - 1,
          "end_s": t, "end_x": state.x, "end_y": state.y}


def cases():
  for config in product(("left", "right"), (40., 41.5), (14., 16., 20., 26.), (3., 4.)):
    for fault, lead, arm in product(FAULTS, LEADS, ARMS):
      yield run(Layout(*config), fault, arm, lead)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  write(args.csv, list(cases()))


if __name__ == "__main__":
  main()
