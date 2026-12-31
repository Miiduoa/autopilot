"""Desktop-only intersection experiment, with scripted lane arrows, lights and road geometry.

Use isolated navd messages to select synthetic bends. The longitudinal loop
has no lateral actuation. Score the resulting speed trace offline using a
kinematic path replay and a separately specified intended maneuver and light.
"""
import argparse
import csv
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np

from openpilot.common.params import Params
from openpilot.sunnypilot.selfdrive.controls.lib.steer_limit_speed import PARAM
from openpilot.tools.corolla_sil.junction_nav import JunctionNav
from openpilot.tools.corolla_sil.junction_path import evaluate_path
from openpilot.tools.corolla_sil.route_turns import APPROACH, EXTRA_DELAY, RAMP, quarter_turn
from openpilot.tools.corolla_sil.signals import CASES as LIGHTS
from openpilot.tools.corolla_sil.signals import PLANTS, Observation, SignalMemory
from openpilot.tools.corolla_sil.sim import ClosedLoop, Result, Scenario, isolated_params

LINE = 36.  # initial front bumper to stop line, m
TURN = 44.  # initial rear axle to beginning of the curvature ramp, m
DURATION = 30.
RADII = {"left": 18., "right": 12.}
POLICIES = ("remember", "confirm", "pace")
OBSERVATIONS = {c.name: c.observations for c in LIGHTS}
TURN_ACCEL = 1.25  # m/s^2, experimental lateral budget for a synthetic forecast only


@dataclass(frozen=True)
class Case:
  name: str
  light: str = "clear_green"
  green_at: float = 0.  # truth, never read by the simulated perception
  outage: tuple[int, int] = (0, 0)  # 1 Hz updates that receive an already stale fix
  wrong_route: bool = False
  wrong_arrow: bool = False
  line_bias: float = 0.


CASES = (
  Case("green"),
  Case("red", "red_then_green", 10.),
  Case("unseen_red", "unseen_red", 10.),
  Case("late_red", "late_red", 10.),
  Case("wrong_green", "clear_green", 10.),
  Case("wrong_red_loss", "false_red_then_loss"),
  Case("line_far", "red_then_green", 10., line_bias=4.),
  Case("no_fix", outage=(0, 30)),
  Case("lost_fix", outage=(2, 30)),
  Case("late_loss", outage=(4, 30)),
  Case("recovered", outage=(2, 8)),
  Case("wrong_route", wrong_route=True),
  Case("wrong_arrow", wrong_arrow=True),
  Case("both_wrong", wrong_route=True, wrong_arrow=True),
)


@dataclass(frozen=True)
class Inputs:
  """Only the observations available to the experiment. No scoring labels."""
  route: str
  arrow: str
  lights: tuple[tuple[float, Observation], ...]
  outage: tuple[int, int]
  line: float

  def light(self, t: float) -> Observation:
    return next((s for at, s in reversed(self.lights) if at <= t), "unknown")


def inputs(case: Case, direction: str) -> Inputs:
  opposite = {"left": "right", "right": "left"}[direction]
  return Inputs(opposite if case.wrong_route else direction, opposite if case.wrong_arrow else direction,
                OBSERVATIONS[case.light], case.outage, LINE + case.line_bias)


def geometry(direction: str | None) -> tuple[list[float], list[float]]:
  if direction is None:
    return [0., TURN], [0., 0.]
  s, k = quarter_turn(RADII[direction], direction == "left")
  return [0.] + [x - APPROACH + TURN for x in s[1:]], k


class Evidence:
  def __init__(self, policy: str):
    if policy not in POLICIES:
      raise ValueError(policy)
    self.policy = policy
    self.signal = SignalMemory()
    self.current: str | None = None
    self.last: str | None = None

  def update_nav(self, direction: str | None) -> None:
    if direction is not None and direction not in RADII:
      raise ValueError(direction)
    self.current = direction
    if direction is not None:
      self.last = direction

  def waiting(self, t: float, light: Observation, arrow: str) -> bool:
    red = self.signal.update(t, light)
    if self.policy == "remember":
      return red
    since = self.signal.green_since
    return self.current is None or self.current != arrow or since is None or t - since < .5


def forecast(x: float, v: float, a: float, line: float, waiting: bool, pace: str | None) -> tuple[float, bool]:
  """Synthetic model action for this frame; same acceleration also generates the model trajectory."""
  if waiting and x < line:
    need = v ** 2 / (2 * max(.5, line - x - 3.))
    return -min(3., max(.5, need)), v < .5
  accel = a + .5
  if pace is not None and x < geometry(pace)[0][-1]:
    # Compare the existing planner with an input that anticipates a slower
    # corner, without changing its limits, controller or CAN behavior.
    distance = max(TURN - x, v, 2.)
    accel = min(accel, max(-2., (TURN_ACCEL * RADII[pace] - v ** 2) / (2 * distance)))
  return accel, False


class JunctionLoop(ClosedLoop):
  def __init__(self, obs: Inputs, plant: str, policy: str, nav: JunctionNav):
    self.obs = obs
    self.nav = nav
    self.evidence = Evidence(policy)
    self.fixes: list[tuple[float, str | None, float | None]] = []
    self.waits: list[float] = []
    self.limited = False
    super().__init__(Scenario("junction", DURATION, v0=30. / 3.6, set_speed_kph=30., curvature=geometry(None)), plant=PLANTS[plant])

  def _perceive(self, t: float, v_ego: float, a_ego: float, states: list):
    x = self.car.plant.x
    obs = self.obs
    waiting = False
    if x < obs.line:
      if int(t) == len(self.fixes):
        stale = obs.outage[0] <= t < obs.outage[1]
        route = self.nav.step(t, float(x), outage=stale)
        self.fixes.append((t, route, self.nav.distance_m))
        self.evidence.update_nav(route)
        self.sc.curvature = geometry(self.evidence.last)
      waiting = self.evidence.waiting(t, obs.light(t), obs.arrow)
      if waiting:
        self.waits.append(t)
    # Capture decisions only until the observed line. Thereafter this
    # benchmark freezes the selected path, including a missing/wrong one.
    acceleration, stop = self._forecast(t, v_ego, a_ego, waiting)
    self.sc.e2e_accel = ([t], [acceleration])
    radar, model = super()._perceive(t, v_ego, a_ego, states)
    model.action.shouldStop = stop
    return radar, model

  def _forecast(self, t: float, v: float, a: float, waiting: bool) -> tuple[float, bool]:
    paced = self.evidence.last if self.evidence.policy == "pace" else None
    return forecast(self.car.plant.x, v, a, self.obs.line, waiting, paced)

  def _set_alerts(self, cs, cc) -> None:
    self.limited |= bool(self.planner.steer_limit_speed.active)


def replay(obs: Inputs, plant: str, policy: str, *, duration: float = DURATION) -> tuple[JunctionLoop, Result]:
  with isolated_params(), JunctionNav(obs.route, TURN) as nav:
    Params().put_bool(PARAM, True, block=True)
    loop = JunctionLoop(obs, plant, policy, nav)
    loop.sc.duration = duration
    result = loop.run()
  validate_replay(loop, result)
  return loop, result


def validate_replay(loop: JunctionLoop, result: Result) -> None:
  obs = loop.obs
  c = result.cols
  limiter = loop.planner.steer_limit_speed
  if result.blocked_tx or result.can_invalid or result.safety_invalid or result.disengagements or result.collided:
    raise RuntimeError(f"Invalid longitudinal replay: {result.summary()}")
  if limiter.limit is None or not limiter.enabled or not np.all(c["enabled"][result.t >= 1.] * c["controls_allowed"][result.t >= 1.]):
    raise RuntimeError("Expected continuous simulated control and configured curve limiter")
  if not all(np.isfinite(c[key]).all() for key in ("x", "v_true", "a_true", "pcm_cmd")) or np.any(np.diff(c["x"]) < 0.):
    raise RuntimeError("Expected finite forward trace")
  for t, route, distance in loop.fixes:
    stale = obs.outage[0] <= t < obs.outage[1]
    if stale:
      if route is not None or distance is not None:
        raise RuntimeError("Stale location used as fresh guidance")
    elif route != obs.route or distance is None or not math.isclose(distance, TURN - np.interp(t, result.t, c["x"]), abs_tol=.1):
      raise RuntimeError("Unexpected route output on synthetic straight")


def at_station(t: np.ndarray, x: np.ndarray, v: np.ndarray, station: float) -> tuple[float | None, float | None]:
  """First arrival, even for a plateau exactly on the boundary. No extrapolation."""
  i = int(np.searchsorted(x, station))
  if i == len(x):
    return None, None
  if i == 0:
    raise ValueError("Boundary must start ahead of the vehicle")
  return float(np.interp(station, x[i-1:i+1], t[i-1:i+1])), 3.6 * float(np.interp(station, x[i-1:i+1], v[i-1:i+1]))


def evaluate(case: Case, direction: str, plant: str, policy: str) -> dict:
  loop, result = replay(inputs(case, direction), plant, policy)
  t, x, v = result.t, result.cols["x"], result.cols["v_true"]
  crossing, kph = at_station(t, x, v, LINE)
  _, entry = at_station(t, x, v, TURN + RAMP)
  stop = np.flatnonzero((x < LINE) & (v == 0.))
  at_line = [fix for fix in loop.fixes if crossing is not None and fix[0] <= crossing]
  latest = at_line[-1][1] if at_line else None
  chosen = loop.evidence.last
  if crossing is not None and chosen != next((fix[1] for fix in reversed(at_line) if fix[1] is not None), None):
    raise RuntimeError("Path changed after true stop line")
  lag = float(loop.CP.steerActuatorDelay)
  reference = geometry(direction)

  def path(delay, preview):
    return evaluate_path(t, x, v, loop.sc.curvature, reference, loop.CP.carFingerprint, delay, preview)

  raw = path(lag, 0.)
  predicted = path(lag, lag)
  slow = path(lag + EXTRA_DELAY, lag)
  before = (x < LINE) & (v > .3)
  return {
    "case": case.name, "intended": direction, "plant": plant, "policy": policy, "green_at_s": case.green_at,
    "line_bias_m": case.line_bias, "arrow": loop.obs.arrow, "stale_fixes": sum(r is None for _, r, _ in loop.fixes),
    "last_turn": chosen, "current_at_line": latest, "crossing_s": crossing, "crossing_kph": kph,
    "red_entry": crossing is not None and crossing < case.green_at,
    "wrong_path": crossing is not None and chosen != direction,
    "first_stop_s": float(t[stop[0]]) if stop.size else None, "first_gap_m": float(LINE - x[stop[0]]) if stop.size else None,
    "peak_decel_before_line": float((-result.cols["a_true"][before]).max(initial=0.)),
    "waiting_s": len(loop.waits) * .05, "limiter_active": loop.limited, "bend_kph": entry,
    "reached_exit_station": predicted.exited, "delay_s": lag, "yaw_deg": predicted.end_yaw_deg,
    "uncompensated_m": raw.margin_m, "preview_m": predicted.margin_m, "extra_delay_m": slow.margin_m,
  }


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--csv", type=Path, required=True)
  parser.add_argument("--jobs", type=int, default=2)
  args = parser.parse_args()
  trials = list(product(CASES, RADII, PLANTS, POLICIES))
  with ProcessPoolExecutor(args.jobs) as pool, args.csv.open("w", newline="") as f:
    writer = None
    for row in pool.map(evaluate, *zip(*trials, strict=True)):
      if writer is None:
        writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
        writer.writeheader()
      writer.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})
      f.flush()


if __name__ == "__main__":
  main()
