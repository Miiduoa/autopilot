"""Desktop-only sensitivity of the first metres after standstill. No onroad services."""
from collections import deque
from dataclasses import dataclass, replace
from itertools import product
import math
from unittest.mock import patch

from openpilot.common.swaglog import cloudlog
from openpilot.tools.corolla_sil import brake_choice as bc, cruise_restart as cr, departure_hold as dh, sim

PROFILES = ("base", "delay", "lag", "both", "early", "late")
MODES = ("receipt", "pace")
CUTS = (None, 1400, 1420)


@dataclass(frozen=True)
class Trial:
  vehicle: str
  profile: str
  mode: str
  case: dh.Scenario

  def __post_init__(self):
    if self.vehicle not in cr.PLANTS or self.profile not in PROFILES or self.mode not in MODES:
      raise ValueError("Unknown SIL setup")

  def after_stop(self):
    p = cr.PLANTS[self.vehicle]
    return replace(p, brake_delay=round(p.brake_delay + .10*(self.profile in ("delay", "both")), 2),
                   brake_tau=round(p.brake_tau + .15*(self.profile in ("lag", "both")), 2),
                   launch_delay=round(p.launch_delay + .20*((self.profile == "late")-(self.profile == "early")), 2))


def grid():
  for vehicle, profile, mode in product(cr.PLANTS, PROFILES, MODES):
    for cut in CUTS:
      yield Trial(vehicle, profile, mode, dh.Scenario("roll8", cut))
    yield Trial(vehicle, profile, mode, dh.Scenario("ghost", 1400))
    if profile == "base":
      yield Trial(vehicle, profile, mode, dh.Scenario("ghost"))
      yield Trial(vehicle, profile, mode, dh.Scenario("ghost", 1420))
      yield Trial(vehicle, profile, mode, dh.Scenario("exit", 1400))


def reserve_history(car, after):
  # Keep enough history from t=0 for every post-stop delay, without padding it at the switch.
  ticks = 1+round(max(after.brake_delay, after.gas_delay, car.p.brake_delay, car.p.gas_delay)/car.dt)
  if car.x or len(car.requests) > ticks or any(car.requests):
    raise ValueError("Reserve before starting the simulated vehicle")
  car.requests = deque([0.]*ticks, maxlen=ticks)


def pace(mode, state, available, stop, target):
  """Use only the delivered data in the pre-existing departure memory, never the true gap."""
  if mode not in MODES or not math.isfinite(target):
    raise ValueError("Invalid target or mode")
  if mode == "receipt" or not available or stop or state.distance is None:
    return target
  return min(target, 0. if state.latched else .55)


class Loop(bc.Loop):
  def __init__(self, trial):
    super().__init__(trial.case, trial.vehicle, "receipt")
    self.trial = trial
    self.after = trial.after_stop()
    reserve_history(self.car.plant, self.after)
    self.applied = []

  def _frames(self, t):
    if self.car.frame == cr.START:
      car = self.car.plant
      if car.v or car.launch_timer or not car.standstill:
        raise ValueError("Initial approach has not ended")
      car.p = self.after
    return super()._frames(t)

  def evaluate(self, active, cs, target, incoming, limits):
    ready, _, _, raw, previous = self.history[-1]
    adjusted = pace(self.trial.mode, self.states[-1], ready, raw or previous, target)
    self.applied.append(adjusted)
    return super().evaluate(active, cs, adjusted, incoming, limits)


def capture(trial, *, curve=None):
  with sim.isolated_params(), patch.object(cloudlog, "handlers", []):
    loop = Loop(trial)
    if curve is not None:
      if trial.case != dh.Scenario("ghost", 1400):
        raise ValueError("Only use a recorded cue for the fixed false-departure experiment")
      loop.ghost.speed = curve.script(loop.ghost.speed)
    with loop.monitor, patch.object(loop.LoC, "update", loop.decide), patch.object(loop.CI, "apply", loop.checked_apply):
      r = loop.run()
  return (r, loop.status, loop.history, loop.samples, loop.car.plant.v), loop.states, loop.decisions, loop.applied
