"""Desktop stop-line experiment. Inputs are scripted observations, never images or real lights.

Use the existing simulated model action interface and measure red entries against a
separate signal timeline. No traffic signal recognition, turn or right-of-way inference.
"""
import csv
import sys
from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np

from openpilot.tools.corolla_sil.plant import NOMINAL, PESSIMISTIC
from openpilot.tools.corolla_sil.sim import ClosedLoop, Scenario, isolated_params

Observation = Literal["red", "green", "unknown"]
PLANTS = {"nominal": NOMINAL, "slow": PESSIMISTIC}


@dataclass(frozen=True)
class SignalCase:
  name: str
  green_at: float  # physical change, s from simulation start
  observations: tuple[tuple[float, Observation], ...]
  kph: int = 30
  line_m: float = 36.
  duration: float = 16.

  def sample(self, t: float) -> Observation:
    for at, state in reversed(self.observations):
      if t >= at:
        return state
    return "unknown"


CASES = (
  SignalCase("red_then_green", 10., ((0., "red"), (10., "green"))),
  SignalCase("unseen_red", 10., ((10., "green"),)),
  SignalCase("late_red", 10., ((3., "red"), (10., "green"))),
  SignalCase("outage_on_approach", 10., ((0., "red"), (1.5, "unknown"), (4.5, "red"), (10., "green"))),
  SignalCase("outage_at_stop", 10., ((0., "red"), (3., "unknown"), (8., "red"), (10., "green")), kph=0, line_m=2.),
  SignalCase("false_green", 10., ((0., "red"), (1.5, "green"), (1.9, "red"), (10., "green"))),
  SignalCase("green_unseen", 10., ((0., "red"), (9., "unknown"))),
  SignalCase("clear_green", 0., ((0., "green"),)),
  SignalCase("false_red_then_loss", 0., ((0., "green"), (1., "red"), (1.2, "unknown"))),
)


class SignalMemory:
  """Test the trade-off of keeping the last red until half a second of green."""
  def __init__(self):
    self.red = False
    self.green_since: float | None = None

  def update(self, t: float, observation: Observation) -> bool:
    if observation == "red":
      self.red = True
    if observation != "green":
      self.green_since = None
    elif self.green_since is None:
      self.green_since = t
    elif t - self.green_since >= .5:
      self.red = False
    return self.red


class SignalLoop(ClosedLoop):
  def __init__(self, case: SignalCase, plant: str, memory: bool):
    self.case = case
    self.memory = SignalMemory() if memory else None
    super().__init__(Scenario(case.name, case.duration, v0=case.kph / 3.6, set_speed_kph=30.), plant=PLANTS[plant])

  def _perceive(self, t: float, v_ego: float, a_ego: float, states: list):
    radar, model = super()._perceive(t, v_ego, a_ego, states)
    observation = self.case.sample(t)
    stop = self.memory.update(t, observation) if self.memory else observation == "red"
    if stop and self.car.plant.x < self.case.line_m:
      # Synthetic model policy sees exact distance only after observing red.
      # Use the same scripted stopping profile for both observation strategies.
      gap = self.case.line_m - self.car.plant.x
      need = v_ego ** 2 / (2 * max(.5, gap - 3.))
      model.action.desiredAcceleration = -min(3., max(.5, need))
      model.action.shouldStop = v_ego < .5
    return radar, model


@dataclass(frozen=True)
class SignalResult:
  case: str
  plant: str
  memory: bool
  crossing_s: float | None
  red_entry: bool
  crossed_on_green: bool
  crossing_speed_kph: float | None
  min_before_line_kph: float
  peak_decel_before_line: float
  end_gap_m: float


def evaluate(case: SignalCase, plant: str, memory: bool, *, initial_red: bool = False) -> SignalResult:
  if initial_red and not memory:
    raise ValueError("Initial red requires signal memory")
  with isolated_params():
    loop = SignalLoop(case, plant, memory)
    if initial_red:
      assert loop.memory is not None
      loop.memory.red = True
    result = loop.run()
  c = result.cols
  if result.blocked_tx or result.can_invalid or result.safety_invalid or result.disengagements or not np.all(c["enabled"][result.t >= 1.]):
    raise RuntimeError(f"Invalid signal simulation: {result.summary()}")
  i = int(np.searchsorted(c["x"], case.line_m))
  if i == 0 or not np.all(np.isfinite(c["x"])) or np.any(np.diff(c["x"]) < 0):
    raise RuntimeError("Expected a forward approach from before the line")
  crossing = speed = None
  if i < len(result.t):
    crossing = float(np.interp(case.line_m, c["x"][i-1:i+1], result.t[i-1:i+1]))
    speed = float(np.interp(case.line_m, c["x"][i-1:i+1], c["v_true"][i-1:i+1]) * 3.6)
  decel = -c["a_true"][:i][c["v_true"][:i] > .3]
  return SignalResult(case.name, plant, memory, crossing, crossing is not None and crossing < case.green_at,
                      crossing is not None and crossing >= case.green_at, speed, float(c["v_true"][:i].min() * 3.6),
                      float(decel.max(initial=0.)), float(case.line_m - c["x"][-1]))


def main() -> None:
  writer = csv.DictWriter(sys.stdout, fieldnames=list(SignalResult.__annotations__), lineterminator="\n")
  writer.writeheader()
  for case in CASES:
    for plant in PLANTS:
      for memory in (False, True):
        result = evaluate(case, plant, memory)
        writer.writerow({k: round(v, 3) if isinstance(v, float) else v for k, v in asdict(result).items()})
        sys.stdout.flush()


if __name__ == "__main__":
  main()
