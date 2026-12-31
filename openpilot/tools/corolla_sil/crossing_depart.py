"""Desktop-only time to clear a crossing after an advisory release from rest."""
from dataclasses import dataclass, replace

from openpilot.tools.corolla_sil import crossing_rays as rays, crossing_side as side, crossing_side_sil as sil, moving_replay as replay

SWITCH = 600  # post-stop transition in the simulated plant, 100 Hz
BUDGETS = (4.5, 5.5)


@dataclass(frozen=True)
class Profile:
  extra: float = 0.       # additional time waiting for launch, seconds
  lag: float = 0.         # increase in the gas response time constant
  scale: float = 1.       # multiplier of the plant gain after the stop
  rule: str = "watch"

  def parameters(self, vehicle):
    p = replay.PLANTS[vehicle]
    return replace(p, launch_delay=round(p.launch_delay+self.extra, 2), gas_tau=round(p.gas_tau+self.lag, 2),
                   gain=round(p.gain*self.scale, 3))


PROFILES = {"base": Profile(), "wait": Profile(rule="wait"),
            "plus25": Profile(.25), "plus50": Profile(.50), "plus75": Profile(.75),
            "lag": Profile(lag=.25), "gain": Profile(scale=.80),
            "combined": Profile(.50, .25, .80), "wait_combined": Profile(.50, .25, .80, "wait"),
            "severe": Profile(2.50, .25, .80)}


@dataclass(frozen=True)
class Case:
  vehicle: str
  delay: int
  profile: str

  def __post_init__(self):
    if (self.vehicle, self.delay) not in sil.grid() or self.profile not in PROFILES or type(self.delay) is not int:
      raise ValueError("Unknown desktop departure")

  @property
  def setting(self):
    return PROFILES[self.profile]


def grid():
  for name in PROFILES:
    for vehicle, delay in sil.grid():
      yield Case(vehicle, delay, name)


class Loop(replay.Replay):
  def __init__(self, observer, case, speed):
    super().__init__(observer.plan, speed, case.vehicle)
    self.selection = observer
    self.after = case.setting.parameters(case.vehicle)
    self.timers = []

  def _frames(self, t):
    car = self.car.plant
    if self.car.frame == SWITCH:
      if not car.standstill or car.launch_timer or car.a:
        raise ValueError("Expected an already settled stop")
      car.p = self.after
    self.timers.append(car.launch_timer)
    return super()._frames(t)


class Continued(side.Sensor):
  """Keep the final stationary geometry. The camera is recomputed at every new vehicle pose."""
  def __init__(self):
    super().__init__("linger")
    if self.surface[-1] != self.surface[-2]:
      raise ValueError("Unexpected moving subject")

  def capture(self, i, travel):
    return super().capture(min(i, rays.N-1), travel)


def capture(case, *, extend=False):
  sensor = Continued() if extend else side.Sensor("linger")
  live = sil.Live(sensor, case.setting.rule, case.delay)
  with replay.isolated_params():
    loop = Loop(live, case, sensor.world.scene.speed)
    if extend:
      loop.sc.duration += 3.
    result = loop.run()
  replay.validate(result)
  return result, loop.log, live.frames, live.commands, loop.timers
