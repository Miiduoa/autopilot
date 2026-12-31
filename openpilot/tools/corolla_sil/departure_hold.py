"""Desktop-only paired trials of a lost lead during the first metres after a stop."""
from dataclasses import dataclass, replace
import math
from unittest.mock import patch

from openpilot.common.swaglog import cloudlog
from openpilot.tools.corolla_sil import cruise_restart as cr, lead_departure as ld, sim

MODES = ("progress", "stopped", "depart")
CONFIRM_CUTS = (1175, 1180, 1210, 1450)
WORLDS = ("roll8", "ghost")
CUTS = (None, 1140, 1175, 1180, 1185, 1210, 1325, 1450)
DURATIONS = (5, 50)
EXITS = (1210, 1325, 1450)
DELAYS = (68, 91)  # Sensitivity to hypothetical launch timing, centiseconds.
TIMING_CUTS = (1175, 1185)


@dataclass(frozen=True)
class Scenario:
  world: str
  cut: int | None = None
  duration: int | None = None

  def __post_init__(self):
    if self.world not in (*WORLDS, "exit"):
      raise ValueError("Unknown lead movement")
    if self.cut is not None and (type(self.cut) is not int or self.cut % 5 or not cr.START <= self.cut < cr.END):
      raise ValueError("Expected a 20 Hz sample")
    if self.duration is not None and (self.cut is None or type(self.duration) is not int or self.duration <= 0
                                     or self.duration % 5 or self.cut + self.duration >= cr.END):
      raise ValueError("Invalid return time")
    if self.world == "exit" and (self.duration is not None or self.cut is None):
      raise ValueError("An actual lane exit requires a time and no reappearance")

  @property
  def back(self):
    return None if self.cut is None or self.duration is None else self.cut + self.duration


def scenes():
  for cut in CUTS:
    for case in WORLDS:
      yield Scenario(case, cut)
  for cut in EXITS:
    yield Scenario("exit", cut)
  for duration in DURATIONS:
    for case in WORLDS:
      yield Scenario(case, 1210, duration)


@dataclass(frozen=True)
class State:
  distance: float | None
  latched: bool


class Memory:
  """A simulated additional stop. No position labels, scenario times or access to the plant."""
  def __init__(self, mode):
    if mode not in (*MODES, "confirm"):
      raise ValueError("Invalid comparator")
    self.mode = mode
    self.missing = False
    self.state = State(None, False)

  def step(self, available, stopped, speed, update, reading):
    if not available or self.mode == "progress":
      self.missing = False
      self.state = State(None, False)
    elif not self.state.latched:
      if not math.isfinite(speed):
        raise ValueError("Invalid simulated speed")
      distance = self.state.distance
      if not stopped and distance is not None:
        # Approximate forward distance since this stop using only delivered ego speed.
        distance -= max(0., speed) * sim.DT_CTRL
        if self.mode == "stopped" or distance <= 0.:
          distance = None
      if update and stopped and distance is None and reading is not None and reading.agrees():
        if reading.radar <= 8. and max(abs(reading.speed), abs(reading.motion)) <= .25:
          distance = reading.radar
      # A return cannot prove which vehicle was seen. Only a loss of authority clears the latch.
      missing = bool(update and distance is not None and reading is None)
      lost = missing and (self.mode != "confirm" or self.missing)
      if update or distance is None:
        self.missing = missing
      self.state = State(distance, lost)
    return self.state


class Loop(ld.Loop):
  def __init__(self, case, vehicle, mode):
    super().__init__("roll8" if case.world == "exit" else case.world, vehicle, 1, "progress")
    self.case = case
    self.memory = Memory(mode)
    self.states = []
    self.long_update = self.ordinary
    self.ordinary = self.add_stop

  def _frames(self, t):
    if self.case.world == "exit" and self.car.frame == self.case.cut:
      self.sc.targets.remove(self.near)
    return super()._frames(t)

  def _perceive(self, t, v_ego, a_ego, states):
    # Keep the physical scene intact. Only the issued observations are missing.
    i = self.car.frame
    if self.case.world != "exit" and self.case.cut is not None and i >= self.case.cut:
      self.silent_from = self.case.cut if self.case.back is None or i < self.case.back else None
    return super()._perceive(t, v_ego, a_ego, states)

  def add_stop(self, active, cs, target, previous_stop, limits):
    ready, stopped, signal, original, hold = self.history[-1]
    if previous_stop != (original or hold):
      raise ValueError("Lost upstream stop request")
    state = self.memory.step(ready, stopped, cs.vEgo, self.car.frame % sim.MODEL_DECIMATION == 0, signal)
    self.states.append(state)
    return self.long_update(active, cs, target, previous_stop or state.latched, limits)


def capture(case, vehicle, mode, delay=None, *, extend=False):
  if vehicle not in cr.PLANTS:
    raise ValueError("Unknown simulated response")
  with sim.isolated_params(), patch.object(cloudlog, "handlers", []):
    loop = Loop(case, vehicle, mode)
    if extend:
      loop.sc.duration += ld.EXTENSION/100.
    if delay is not None:
      if vehicle != "nominal" or delay not in DELAYS:
        raise ValueError("Unspecified launch sensitivity case")
      loop.car.plant.p = replace(loop.car.plant.p, launch_delay=delay/100.)
    with loop.monitor, patch.object(loop.LoC, "update", loop.decide):
      result = loop.run()
  return (result, loop.status, loop.history, loop.samples, loop.car.plant.v), loop.states
