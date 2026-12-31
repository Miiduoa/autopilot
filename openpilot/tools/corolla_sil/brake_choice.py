"""Same-state longitudinal comparisons for the flat, synthetic Corolla SIL only."""
from copy import copy
from dataclasses import dataclass
from unittest.mock import patch

import numpy as np

from opendbc.car.toyota import carcontroller as toyota
from openpilot.common.swaglog import cloudlog
from openpilot.tools.corolla_sil import cruise_restart as cr, departure_hold as dh, sim

METHODS = ("command", "receipt")
ALL = (*METHODS, "rest")
REST_CUTS = (1210, 1325, 1450)


@dataclass(frozen=True)
class Estimate:
  control: float
  stopping: bool
  limited: float | None = None
  integral: float | None = None
  pcm: float | None = None
  permit: bool | None = None


@dataclass(frozen=True)
class Decision:
  frame: int
  ordinary: Estimate
  additional: Estimate
  used: bool


def compare(method, ordinary, additional, *, rest=False):
  """Choose only whether to add an experimental stop. No direct actuator output."""
  if method not in ALL:
    raise ValueError("Unknown comparison")
  if additional.control > ordinary.control:
    return False
  if method != "command" and ordinary.pcm is not None:
    allowed = (not ordinary.permit or additional.permit)
    if method == "rest" and rest and additional.permit and additional.pcm <= 0.:
      return True
    return additional.pcm <= ordinary.pcm and allowed
  return True


def estimate(loop, cs, target, stop, limits):
  # Inspect only the current delivered car state. LongControl's integral must not advance twice.
  trial = copy(loop.LoC)
  trial.pid = copy(loop.LoC.pid)
  value = sim.LongControl.update(trial, True, cs, target, stop, limits)
  stopping = trial.long_control_state == sim.LongCtrlState.stopping
  request = float(np.float32(value))
  cc = loop.CI.CC
  if cc.frame != loop.car.frame:
    raise ValueError("Mismatched synthetic clocks")
  if cc.frame % 3:
    return Estimate(request, stopping)

  # Numerical check of the flat, non-hybrid model. No alternate packet is built or sent.
  state = loop.CI.CS
  if (cc.pitch.x != 0. or cc.pitch_hp.x != 0. or not cc.CP_SP.flags & toyota.ToyotaFlagsSP.LIGHT_STANDSTILL_HOLD
      or cc.CP.carFingerprint != sim.CAR.TOYOTA_COROLLA_TSS2 or cc.CP.flags & toyota.ToyotaFlags.SECOC.value):
    raise ValueError("Outside the fixed desktop model")
  hold, filtered, pid = copy(cc.standstill_hold), copy(cc.aego), copy(cc.long_pid)
  hold.update(stopping, state.out.standstill, True, 0.)
  limited = toyota.rate_limit(hold.apply(request), cc.prev_accel, toyota.ACCEL_WINDDOWN_LIMIT, toyota.ACCEL_WINDUP_LIMIT)
  speed = state.out.vEgo
  blended = float(np.interp(speed, [1., 2.], [state.gvc, state.out.aEgo]))
  jerk = (filtered.update(blended)-cc.aego.x)/(sim.DT_CTRL*3)
  forecast = blended + jerk * float(np.interp(speed, [2., 5.], [.25, .5]))
  pid.i -= toyota.ACCEL_PID_UNWIND * float(np.sign(pid.i))
  predicted = pid.update(limited-forecast, speed=speed, feedforward=limited,
                         freeze_integrator=trial.long_control_state != sim.LongCtrlState.pid)
  pcm = float(np.clip(hold.limit(predicted, limited), cc.params.ACCEL_MIN, cc.params.ACCEL_MAX))
  permit = cc.permit_braking
  if min(request, limited) < .2 or stopping:
    permit = True
  elif min(request, limited) > .3:
    permit = False
  return Estimate(request, stopping, float(limited), float(pid.i), pcm, bool(permit))


class Loop(dh.Loop):
  def __init__(self, case, vehicle, method):
    super().__init__(case, vehicle, "depart")
    if method not in ALL:
      raise ValueError("Unexpected comparator")
    self.method = method
    self.decisions = []
    self.moved = False
    self.update_once = self.long_update
    self.long_update = self.evaluate
    self.apply_once = self.CI.apply

  def evaluate(self, active, cs, target, incoming, limits):
    available, _, _, original, previous = self.history[-1]
    upstream = original or previous
    if incoming != (upstream or self.states[-1].latched):
      raise ValueError("Unexpected additional request")
    if not available or not self.states[-1].latched:
      self.moved = False
    elif not cs.standstill:
      self.moved = True
    if not incoming or upstream:
      return self.update_once(active, cs, target, incoming, limits)
    if not available or not active:
      raise ValueError("Comparison would lack authority")
    ordinary, additional = (estimate(self, cs, target, stop, limits) for stop in (False, True))
    used = compare(self.method, ordinary, additional, rest=self.moved and cs.standstill)
    self.decisions.append(Decision(self.car.frame, ordinary, additional, used))
    return self.update_once(active, cs, target, upstream or used, limits)

  def checked_apply(self, control, custom, nanos):
    result = self.apply_once(control, custom, nanos)
    if self.decisions and self.decisions[-1].frame == self.car.frame:
      decision = self.decisions[-1]
      prediction = decision.additional if decision.used else decision.ordinary
      cc = self.CI.CC
      if not isinstance(cc, toyota.CarController):
        raise ValueError("Wrong plant controller")
      if prediction.control != control.actuators.accel:
        raise ValueError("LongControl prediction error")
      if prediction.pcm is not None:
        actual = (cc.prev_accel, cc.long_pid.i, cc.accel, cc.permit_braking)
        expected = (prediction.limited, prediction.integral, prediction.pcm, prediction.permit)
        if actual != expected:
          raise ValueError(f"Postprocessing mismatch at {decision.frame}: {actual} != {expected}")
    return result


def capture(case, vehicle, method):
  if vehicle not in cr.PLANTS:
    raise ValueError("Unknown response")
  with sim.isolated_params(), patch.object(cloudlog, "handlers", []):
    loop = Loop(case, vehicle, method)
    with loop.monitor, patch.object(loop.LoC, "update", loop.decide), patch.object(loop.CI, "apply", loop.checked_apply):
      r = loop.run()
  return (r, loop.status, loop.history, loop.samples, loop.car.plant.v), loop.states, loop.decisions
