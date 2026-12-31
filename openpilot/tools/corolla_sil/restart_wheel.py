"""Paired desktop-only fault injection into the distance memory of the restart experiment."""
from dataclasses import dataclass
import math
from unittest.mock import patch

from openpilot.common.swaglog import cloudlog
from openpilot.tools.corolla_sil import cruise_restart as cr, departure_hold as dh, restart_reserve as rr, sim

CUT = 1500


@dataclass(frozen=True)
class Fault:
  delay: int = 0  # ticks at 100 Hz, standstill flag only
  bias: float = 0.  # m/s, displacement integrator only

  def __post_init__(self):
    if type(self.delay) is not int or not 0 <= self.delay <= 100 or not math.isfinite(self.bias):
      raise ValueError("Bad wheel experiment")


class Branch:
  """Feed only the memory with a lagged flag and biased speed, retaining ordinary control inputs."""
  def __init__(self, fault):
    self.fault = fault
    self.memory = dh.Memory("depart")
    self.flags = []
    self.samples = []

  def step(self, available, stopped, speed, update, reading):
    i = len(self.flags)
    self.flags.append(stopped)
    if i >= cr.START:
      stopped = self.flags[i-self.fault.delay]
      speed += self.fault.bias
    self.samples.append((stopped, speed))
    return self.memory.step(available, stopped, speed, update, reading)


def capture(t, fault):
  with sim.isolated_params(), patch.object(cloudlog, "handlers", []):
    loop = rr.Loop(t)
    branch = Branch(fault)
    with patch.object(loop, "memory", branch):
      with loop.monitor, patch.object(loop.LoC, "update", loop.decide), patch.object(loop.CI, "apply", loop.checked_apply):
        r = loop.run()
  return ((r, loop.status, loop.history, loop.samples, loop.car.plant.v), loop.states, loop.decisions, loop.applied), branch.samples


def arms(vehicle):
  # Exploratory brackets from the earlier unbroken pace traces. Never fed to the ordinary controller.
  lower, upper = {"nominal": (.56, .57), "slow": (.47, .48)}[vehicle]
  return (Fault(), Fault(20), Fault(0, -.20), Fault(0, lower), Fault(0, upper), Fault(20, upper))


def grid(vehicle):
  for fault in arms(vehicle):
    for case in (dh.Scenario("roll8"), dh.Scenario("ghost", CUT), dh.Scenario("exit", CUT)):
      yield rr.Trial(vehicle, "base", "pace", case), fault
  yield rr.Trial(vehicle, "base", "pace", dh.Scenario("ghost", 1400)), Fault()
