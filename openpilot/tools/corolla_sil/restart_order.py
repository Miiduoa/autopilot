"""Desktop-only comparison of lost-lead observations and expiring displacement memory."""
from unittest.mock import patch

from openpilot.common.swaglog import cloudlog
from openpilot.tools.corolla_sil import departure_hold as dh, restart_reserve as rr, restart_wheel as wheel, sim

MODES = ("original", "same", "next")
PERIOD = sim.MODEL_DECIMATION
CUTS = tuple(wheel.CUT+i*PERIOD for i in (-1, 0, 1, 2))


class Expiry:
  """The optional last reference is evidence for a loss, never a usable estimate of current range."""
  def __init__(self, mode):
    if mode not in MODES:
      raise ValueError("Unknown comparison")
    self.mode = mode
    self.memory = dh.Memory("depart")
    self.remembered = None
    self.age = None
    self.rescued = None
    self.events = []

  def step(self, available, stopped, speed, update, reading):
    previous = self.memory.state.distance
    raw = self.memory.step(available, stopped, speed, update, reading)
    if not available or (self.rescued is None and raw.distance is not None):
      self.age = self.remembered = self.rescued = None
    elif self.rescued is None:
      if previous is not None:
        self.age, self.remembered = 0, previous
      elif self.age is not None:
        self.age += 1
      if self.age is not None and self.age > PERIOD:
        self.age = self.remembered = None
      if (update and reading is None and self.age is not None and
          (self.mode == "next" or (self.mode == "same" and self.age == 0))):
        self.rescued = dh.State(self.remembered, True)
    self.events.append((raw, self.age if self.rescued is None else None, self.rescued is not None))
    return raw if self.rescued is None else self.rescued


def grid(vehicle):
  # Retain exactly the two positive biases from the previous stress test.
  fault = wheel.arms(vehicle)[4]
  for cut in CUTS:
    for mode in MODES:
      for world in ("ghost", "exit"):
        yield rr.Trial(vehicle, "base", "pace", dh.Scenario(world, cut)), fault, mode


def capture(t, fault, mode):
  with sim.isolated_params(), patch.object(cloudlog, "handlers", []):
    loop = rr.Loop(t)
    branch = wheel.Branch(fault)
    expiry = Expiry(mode)
    with patch.object(loop, "memory", branch), patch.object(branch, "memory", expiry):
      with loop.monitor, patch.object(loop.LoC, "update", loop.decide), patch.object(loop.CI, "apply", loop.checked_apply):
        r = loop.run()
  trial = (r, loop.status, loop.history, loop.samples, loop.car.plant.v), loop.states, loop.decisions, loop.applied
  return trial, branch.samples, expiry.events
