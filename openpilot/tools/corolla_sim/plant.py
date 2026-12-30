"""
Longitudinal plant for a non-hybrid Toyota Corolla TSS2 (12th generation Corolla / Corolla Altis).

The numbers are not guesses. They come from replaying 400 public CAN segments of real Corolla TSS2 cars
(commaCarSegments, 256 of them non-hybrid) through the real Toyota CarState and fitting the response of the
vehicle to the ACC_CONTROL.ACCEL_CMD that openpilot sent. See docs/altis/SIMULATION.md for the method and the fit.

  what was measured on real cars (non-hybrid)              value used here
  -------------------------------------------------------  -----------------------------
  braking:      delay + lag of about 0.15 - 0.20 s          delay 0.05 s + lag 0.15 s
  accelerating: delay + lag of about 0.30 - 0.40 s          delay 0.05 s + lag 0.30 s
  steady state: slightly more than asked (1.04 - 1.14 x)    gain 1.0
  pulling away: 0.7 - 0.9 s from request to first movement  0.75 s
  at a stop:    PCM stays in state 8, holds with brakes     same

`PESSIMISTIC` is a deliberately slower car. Scenario tests must pass on both, so a result does not depend on
the fit being exactly right.
"""
import math
from collections import deque
from dataclasses import dataclass, replace

from opendbc.car import ACCELERATION_DUE_TO_GRAVITY, DT_CTRL

ACCEL_MIN = -3.5  # m/s^2, what the PCM accepts from ACC_CONTROL, same limits as panda safety
ACCEL_MAX = 2.0


@dataclass(frozen=True)
class PlantParams:
  brake_delay: float = 0.05     # s
  brake_tau: float = 0.15       # s
  gas_delay: float = 0.05       # s
  gas_tau: float = 0.30         # s
  launch_delay: float = 0.75    # s between a positive request at standstill and the first movement
  gain: float = 1.0             # steady state accel / requested accel
  grade_comp_tau: float = 1.5   # s, how fast the PCM cancels a change of road grade on its own
  coast_drag: float = 0.12      # m/s^2 rolling resistance
  coast_aero: float = 0.00035   # 1/m, aero drag: a = coast_aero * v^2
  engine_brake: float = 0.35    # m/s^2 available without friction brakes (PERMIT_BRAKING low)


NOMINAL = PlantParams()
PESSIMISTIC = replace(NOMINAL, brake_delay=0.15, brake_tau=0.30, gas_delay=0.15, gas_tau=0.50, launch_delay=1.0, gain=0.92)


class CorollaPlant:
  def __init__(self, params: PlantParams = NOMINAL, v0: float = 0.0, dt: float = DT_CTRL):
    self.p = params
    self.dt = dt
    self.v = max(v0, 0.0)       # m/s, true speed
    self.x = 0.0                # m, position of the front bumper
    self.a = 0.0                # m/s^2, true acceleration
    self.a_act = 0.0            # m/s^2, what the powertrain / brakes produce on flat ground
    self.grade_comp = 0.0       # m/s^2, the PCM's own grade compensation
    self.launch_timer = 0.0
    n = int(round(max(params.brake_delay, params.gas_delay) / dt)) + 1
    self.requests: deque[float] = deque([0.0] * n, maxlen=n)

  @property
  def standstill(self) -> bool:
    return self.v <= 0.0

  def coast_decel(self) -> float:
    return self.p.coast_drag + self.p.coast_aero * self.v ** 2

  def step(self, accel_cmd: float, permit_braking: bool, grade: float = 0.0, driver_accel: float | None = None) -> None:
    """Advance one tick. accel_cmd is ACC_CONTROL.ACCEL_CMD in m/s^2, grade in rad (positive uphill).
    driver_accel replaces the PCM request while the driver is on a pedal."""
    p = self.p
    req = min(max(accel_cmd, ACCEL_MIN), ACCEL_MAX) * p.gain
    if not permit_braking:
      # without PERMIT_BRAKING the PCM only has engine braking and drag to slow down with
      req = max(req, -(self.coast_decel() + p.engine_brake))
    if driver_accel is not None:
      req = driver_accel
    self.requests.append(req)

    u_brake = self.requests[-1 - int(round(p.brake_delay / self.dt))]
    u_gas = self.requests[-1 - int(round(p.gas_delay / self.dt))]
    accelerating = u_gas > self.a_act and u_gas > 0.0
    u, tau = (u_gas, p.gas_tau) if accelerating else (u_brake, p.brake_tau)

    if self.standstill:
      # a stopped petrol car with a CVT needs a moment before it pulls away
      self.launch_timer = self.launch_timer + self.dt if req > 0.05 else 0.0
      if self.launch_timer < p.launch_delay:
        self.a_act = min(self.a_act + self.dt / tau * (min(u, 0.0) - self.a_act), 0.0)
        self.a = 0.0
        return
    else:
      self.launch_timer = 0.0

    self.a_act += self.dt / max(tau, self.dt) * (u - self.a_act)

    # road grade: gravity acts at once, the PCM takes it out again with a lag, and openpilot adds its own pitch compensation
    gravity = -ACCELERATION_DUE_TO_GRAVITY * math.sin(grade)
    self.grade_comp += self.dt / p.grade_comp_tau * (-gravity - self.grade_comp)
    a = self.a_act + gravity + self.grade_comp

    v = self.v + a * self.dt
    if v <= 0.0:
      # brakes hold the car, it does not roll backwards
      a = -self.v / self.dt if self.v > 0.0 else 0.0
      v = 0.0
    self.x += 0.5 * (self.v + v) * self.dt
    self.v = v
    self.a = a
