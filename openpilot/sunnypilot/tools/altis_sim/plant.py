"""
Longitudinal plant of a TSS2 Corolla / Corolla Altis with the 1.8 L gasoline engine (2ZR + CVT).

The plant is what sits behind the ACC_CONTROL message: Toyota's PCM, the engine/CVT and the brake actuator.
Its structure and numbers were identified from ~3.3 h of public drives (commaCarSegments) of 1.8 L gas Corollas
with openpilot longitudinal control active, see README.md for the method and the fit quality.

  u_d   = ACCEL_CMD delayed by `delay`
  y     = first order lag of u_d                (feed-forward part of the PCM, engine or brake)
  c'    = kc * (u_d - a)                         (PCM's own closed loop, this is what rejects hills)
  a     = y + c - grade                          (grade = g*sin(road pitch), positive uphill)

Engine and brake respond differently, so lag and kc depend on which of the two is working.
Without PERMIT_BRAKING the PCM can only coast, and from a standstill the car needs `launch_delay`
to release the brakes and build torque.
"""
from collections import deque
from dataclasses import dataclass, replace

import numpy as np

DT = 0.01


@dataclass(frozen=True)
class PlantParams:
  delay: float = 0.10          # s, CAN + PCM transport delay
  tau_gas: float = 0.35        # s, engine feed-forward lag
  kc_gas: float = 1.20         # 1/s, PCM closed loop gain while on the engine
  tau_gas_hwy: float = 1.0     # s, the same lag above ~25 m/s, the engine has little torque reserve there
  tau_brake: float = 0.25      # s, brake feed-forward lag
  kc_brake: float = 3.0        # 1/s, PCM closed loop gain while braking, brakes track decel tightly
  launch_delay: float = 0.90   # s, from a positive request at standstill to the wheels turning (0.85-1.2 s in the logs, with `delay`)
  creep_accel: float = 0.40    # m/s^2, idle creep at standstill, fades out by `creep_speed`
  creep_speed: float = 1.8     # m/s
  coast_base: float = 0.15     # m/s^2, coasting decel in D at low speed (engine braking + rolling resistance)
  coast_per_ms: float = 0.012  # m/s^2 per m/s, growth of coasting decel with speed (aero)
  accel_max_low: float = 2.2   # m/s^2, what the engine can deliver at low speed
  power_limit: float = 62.0    # m^2/s^3, a_max = power_limit / v at speed (~87 kW at the wheels for 1400 kg)
  c_max: float = 2.5           # m/s^2, PCM compensation authority

  def scaled(self, lag=1.0, kc=1.0, delay=None, launch=1.0):
    """a slower/faster variant of this car, used to check a tune does not depend on the exact fit"""
    return replace(self, tau_gas=self.tau_gas * lag, tau_gas_hwy=self.tau_gas_hwy * lag, tau_brake=self.tau_brake * lag,
                   kc_gas=self.kc_gas * kc, kc_brake=self.kc_brake * kc,
                   delay=self.delay if delay is None else delay, launch_delay=self.launch_delay * launch)


class LongPlant:
  def __init__(self, params: PlantParams | None = None, v0: float = 0.0, a0: float = 0.0, dt: float = DT):
    self.p = params or PlantParams()
    self.dt = dt
    self.v = float(v0)
    self.a = float(a0)
    self.x = 0.0
    self.y = float(a0)      # feed-forward actuator state
    self.c = 0.0            # PCM compensation state
    self.braking = a0 < self.coast_floor(v0)
    self.launch_timer = 0.0
    self.stopped_time = 0.0
    self.u_hist = deque([float(a0)] * (int(round(self.p.delay / dt)) + 1), maxlen=int(round(self.p.delay / dt)) + 1)

  def coast_floor(self, v: float) -> float:
    """net accel on flat ground with neither gas nor brake applied"""
    creep = self.p.creep_accel * max(0.0, 1.0 - v / self.p.creep_speed)
    return creep - (self.p.coast_base + self.p.coast_per_ms * v) * min(1.0, v / 1.0)

  def accel_ceiling(self, v: float) -> float:
    return min(self.p.accel_max_low, self.p.power_limit / max(v, 1.0))

  def step(self, accel_cmd: float, permit_braking: bool = True, hold: bool = False, grade_accel: float = 0.0, active: bool = True):
    """advance one step. accel_cmd is ACC_CONTROL.ACCEL_CMD, hold is the PCM standstill hold (brakes applied by the PCM)"""
    p, dt = self.p, self.dt
    self.u_hist.append(float(accel_cmd) if active else self.coast_floor(self.v))
    u_d = self.u_hist[0]
    floor = self.coast_floor(self.v)

    # which actuator is working, with a little hysteresis
    req = u_d + self.c
    if req < floor - 0.05:
      self.braking = True
    elif req > floor + 0.05:
      self.braking = False
    braking = self.braking and permit_braking

    if braking:
      tau, kc = p.tau_brake, p.kc_brake
    else:
      tau = float(np.interp(self.v, [15.0, 25.0], [p.tau_gas, p.tau_gas_hwy]))
      kc = p.kc_gas

    self.y += (u_d - self.y) * dt / (tau + dt)
    self.c = float(np.clip(self.c + kc * (u_d - self.a) * dt, -p.c_max, p.c_max))
    f = self.y + self.c  # net force the PCM applies, as accel on flat ground

    if not permit_braking or not active:
      f = max(f, floor)  # can only coast
    f = min(f, self.accel_ceiling(self.v))

    stopped = self.v <= 0.0
    if stopped:
      self.stopped_time += dt
      wants_go = active and (u_d > 0.0) and not hold
      self.launch_timer = self.launch_timer + dt if wants_go else 0.0
      # brakes hold the car until the launch delay has passed
      if hold or not wants_go or self.launch_timer < p.launch_delay:
        self.a = 0.0
        self.y = min(self.y, max(u_d, 0.0)) if wants_go else self.y
        self.c = 0.0
        return self.v, self.a
      f = max(f, 0.0)
    else:
      self.stopped_time = 0.0
      self.launch_timer = 0.0

    a = f - grade_accel
    v = self.v + a * dt
    if v <= 0.0:
      v, a = 0.0, 0.0
    self.x += 0.5 * (self.v + v) * dt
    self.v, self.a = v, a
    return self.v, self.a
