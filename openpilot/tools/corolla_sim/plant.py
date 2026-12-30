"""
Longitudinal plant of the 1.8L gasoline Toyota Corolla / Corolla Altis (TSS2, CVT).

Input is what openpilot puts on the bus (ACC_CONTROL.ACCEL_CMD + PERMIT_BRAKING), output is the
vehicle's true acceleration and speed. The structure and numbers were identified from 4.4 hours of
openpilot-engaged driving on 53 different 1.8L gasoline Corollas in the public commaCarSegments
dataset (see README.md). It is a model of the PCM + engine + CVT + brakes, nothing more:

* brakes respond quickly (~0.2 s total lag) with ~8% more decel than commanded
* the engine/CVT responds slower (0.5 s at city speeds, ~1 s on the highway)
* below ~35 km/h a firm gas request surges to ~1.5x the commanded acceleration
* acceleration is capped by what the engine can deliver at that speed
* the PCM rejects road grade by itself, but slowly
* from a standstill the brakes take ~0.5 s to release before the car moves
"""
from collections import deque
from dataclasses import dataclass, field

import numpy as np

DT = 0.01


@dataclass
class PlantParams:
  brake_gain: float = 1.08
  brake_tau: float = 0.18
  brake_delay: float = 0.05
  gas_delay: float = 0.15
  gas_tau_bp: list = field(default_factory=lambda: [1., 8., 20., 30.])
  gas_tau_v: list = field(default_factory=lambda: [0.45, 0.35, 0.40, 0.90])
  # low speed surge: steady-state accel / commanded accel for firm requests
  surge_bp: list = field(default_factory=lambda: [0., 2., 6., 9., 11.])
  surge_v: list = field(default_factory=lambda: [1.0, 1.55, 1.50, 1.20, 1.0])
  surge_cmd_bp: list = field(default_factory=lambda: [0.6, 0.9])  # no surge for gentle requests
  # most the powertrain gives under ACC at each speed, m/s^2
  a_max_bp: list = field(default_factory=lambda: [0., 6., 10., 15., 20., 25., 30., 40.])
  a_max_v: list = field(default_factory=lambda: [2.9, 2.7, 1.5, 1.2, 1.0, 0.75, 0.6, 0.4])
  # deceleration available without brakes (PERMIT_BRAKING low)
  coast_bp: list = field(default_factory=lambda: [0., 10., 30.])
  coast_v: list = field(default_factory=lambda: [-0.25, -0.35, -0.55])
  grade_comp: float = 0.9      # share of the grade the PCM cancels in steady state
  grade_tau: float = 1.5       # s, how slowly it gets there
  launch_delay: float = 0.5    # s between a positive request at standstill and the car moving


class GasCorollaPlant:
  def __init__(self, v0: float = 0.0, a0: float = 0.0, params: PlantParams | None = None):
    self.p = params or PlantParams()
    self.v = float(v0)
    self.a_act = float(a0)   # acceleration the powertrain/brakes are producing
    self.a = float(a0)       # true vehicle acceleration (after grade)
    self.x = 0.0
    self.grade_comp = 0.0
    self.launch_timer = 0.0
    n = int(round(max(self.p.gas_delay, self.p.brake_delay) / DT)) + 1
    self.cmd_buf = deque([float(a0)] * n, maxlen=n)

  def target(self, cmd: float, permit_braking: bool) -> float:
    p = self.p
    if cmd >= 0.0:
      surge = np.interp(self.v, p.surge_bp, p.surge_v)
      k = 1.0 + (surge - 1.0) * np.interp(cmd, p.surge_cmd_bp, [0.0, 1.0])
      return float(min(k * cmd, np.interp(self.v, p.a_max_bp, p.a_max_v)))
    coast = float(np.interp(self.v, p.coast_bp, p.coast_v))
    if not permit_braking:
      return max(cmd, coast)
    return p.brake_gain * cmd

  def step(self, accel_cmd: float, permit_braking: bool = True, grade_acc: float = 0.0):
    """Advance 10 ms. grade_acc = g*sin(pitch), positive uphill."""
    p = self.p
    self.cmd_buf.append(float(accel_cmd))
    braking = self.cmd_buf[-1] < min(self.a_act, 0.0) and permit_braking
    delay = p.brake_delay if braking else p.gas_delay
    cmd = self.cmd_buf[-1 - int(round(delay / DT))]
    tgt = self.target(cmd, permit_braking)
    tau = p.brake_tau if (tgt < self.a_act and tgt < 0.0) else float(np.interp(self.v, p.gas_tau_bp, p.gas_tau_v))

    self.grade_comp += DT / p.grade_tau * (p.grade_comp * grade_acc - self.grade_comp)

    if self.v <= 0.0:
      # held by the brakes; they need a moment to release once the PCM is asked to go
      self.launch_timer = self.launch_timer + DT if tgt > 0.05 else 0.0
      if self.launch_timer < p.launch_delay:
        self.a_act = self.a = 0.0
        return self.v, self.a
    else:
      self.launch_timer = 0.0

    self.a_act += DT / tau * (tgt - self.a_act)
    self.a = self.a_act - grade_acc + self.grade_comp
    v_new = self.v + self.a * DT
    if v_new <= 0.0:
      v_new = 0.0
      self.a = self.a_act = 0.0
    self.x += 0.5 * (self.v + v_new) * DT
    self.v = v_new
    return self.v, self.a


# Lateral acceleration the EPS can hold at its 1500 unit torque limit, measured on the same cars:
# median |lateral accel| while the steering torque command was above 90% of the limit.
STEER_CAPABILITY_BP = [5., 20., 27.]      # m/s
STEER_CAPABILITY_V = [1.82, 1.87, 3.1]    # m/s^2


def steer_capability(v_ego: float) -> float:
  return float(np.interp(v_ego, STEER_CAPABILITY_BP, STEER_CAPABILITY_V))
