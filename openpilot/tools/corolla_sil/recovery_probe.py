"""Short alert release experiments in the desktop longitudinal simulator only.

Test whether predicted speed lag explains positive cruise demand despite
already reaching the set speed. No signal from future observations, scoring
labels, or the plant's true speed is available to the comparison.
"""
from dataclasses import dataclass
from functools import partial
import math
from unittest.mock import patch

import numpy as np

from openpilot.common.hardware import PC
from openpilot.selfdrive.controls.lib import longitudinal_planner as lp
from openpilot.tools.corolla_sil import camera_pedestrian, moving_replay
from openpilot.tools.corolla_sil.moving_gate import Virtual

DURATIONS = (0, 20, 60)  # ticks on the 20 Hz forecast clock


@dataclass
class Recovery:
  duration: int
  had_line: bool = False
  remaining: int = 0

  def __post_init__(self):
    if type(self.duration) is not int or self.duration not in DURATIONS:
      raise ValueError("Unknown release experiment")

  def step(self, line: bool, speed: float, set_speed: float, cruise: float) -> tuple[float, bool]:
    if type(line) is not bool or not all(map(math.isfinite, (speed, set_speed, cruise))):
      raise ValueError("Invalid synthetic observation")
    if line:
      self.remaining = 0
    elif self.had_line:
      self.remaining = self.duration
    self.had_line = line
    if not self.remaining:
      return cruise, False
    self.remaining -= 1
    # Test only the positive part of the simulated cruise candidate.
    # Keep every negative request and leave all other candidates in place.
    return min(cruise, max(0., set_speed - speed)), True


class Comparison(moving_replay.Replay):
  def __init__(self, plan: Virtual, speed: float, plant: str, *, duration: int):
    if not PC:
      raise RuntimeError("Desktop simulation only")
    super().__init__(plan, speed, plant)
    self.recovery = Recovery(duration)
    self.observations: list[float] = []
    self.samples: list[tuple[float, float, bool]] = []

  def _perceive(self, t: float, v_ego: float, a_ego: float, states: list):
    self.observations.append(float(v_ego))
    return super()._perceive(t, v_ego, a_ego, states)

  def _run(self):
    original = lp.get_cruise_accel

    def compare(v_set, *args, **kwargs):
      if len(self.samples) + 1 != len(self.log) or len(self.observations) != len(self.log):
        raise RuntimeError("Expected one cruise update per forecast")
      request = original(v_set, *args, **kwargs)
      value, active = self.recovery.step(self.log[-1].line is not None, self.observations[-1], v_set, request)
      self.samples.append((request, value, active))
      return value

    # Process-local intervention in one isolated replay. Do not patch the
    # controller, safety hooks, CAN traffic or the simulated vehicle.
    with patch.object(lp, "get_cruise_accel", compare):
      result = super()._run()
    if len(self.samples) != len(self.log):
      raise RuntimeError("Incomplete simulation")
    for name, values in zip(("original_cruise", "probe_cruise", "probe_window"), zip(*self.samples, strict=True), strict=True):
      result.cols[name] = np.repeat(values, 5)[:len(result.t)]
    return result


def trial(scene: moving_replay.Window, plan: Virtual, plant: str, duration: int):
  metrics, result, decisions = moving_replay.execute(scene, plan, plant, loop_factory=partial(Comparison, duration=duration))
  c = result.cols
  startup = camera_pedestrian.startup(c["can_valid"], c["enabled"])
  original, probe, window = c["original_cruise"], c["probe_cruise"], c["probe_window"]
  if (np.any(probe > original) or np.any((original <= 0.) & (original != probe)) or np.any((original != probe) & ~window)
      or np.any((original > 0.) & (probe < 0.)) or np.any(window[::5] & np.array([d.line is not None for d in decisions]))):
    raise ValueError("Unexpected change to the simulated cruise candidate")
  return {**metrics, **startup}, result, decisions


def count(result, end: float) -> dict:
  c = result.cols
  use = (result.t[::5] <= end + 1e-10) & c["probe_window"][::5]
  changed = use & (c["original_cruise"][::5] > c["probe_cruise"][::5])
  return {"probe_ticks": int(use.sum()), "changed_ticks": int(changed.sum()),
          "first_reduction_s": int(np.argmax(changed))/20. if changed.any() else None}
