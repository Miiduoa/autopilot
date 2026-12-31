"""
The virtual Corolla of corolla_sil, with steering.

corolla_sil's car only moves along the road. Here the electric power steering (EPS) is modeled as well, so that the real
lateral controller, the real Toyota CarController and panda's real steering torque checks run in a closed loop:

  STEERING_LKA.STEER_TORQUE_CMD --> EPS motor torque --> lateral acceleration --> curvature --> where the car goes
                                         |                                           |
                               STEER_TORQUE_SENSOR.STEER_TORQUE_EPS        STEER_ANGLE_SENSOR / STEER_TORQUE_SENSOR.STEER_ANGLE

How much lateral acceleration a steering torque gives is the one thing openpilot itself knows about this car: opendbc's
torque_data for TOYOTA_COROLLA_TSS2, measured on real cars (factor 1.99 m/s^2 at full torque, friction 0.196 m/s^2). The plant
uses the same law, so a controller that assumes the right numbers is not flattered: `WEAK` and `SLOW` are cars the controller
is wrong about. The time behavior (delay plus lag of about 0.3 s) is what openpilot assumes before it has learned the car.

This is a model of the steering, not a measurement of yours. It says nothing about tyres, crosswind, road camber or bumps.
"""
import math
from collections import deque
from dataclasses import dataclass, replace

from opendbc.car import DT_CTRL
from opendbc.car.can_definitions import CanData
from opendbc.car.toyota.values import EPS_SCALE, CAR
from opendbc.car.vehicle_model import VehicleModel

from openpilot.tools.corolla_sil.plant import NOMINAL, PlantParams
from openpilot.tools.corolla_sil.simulated_car import SimulatedCorolla

STEER_MAX = 1500            # torque command units at full torque, also panda's limit
MAX_CURVATURE = 0.19        # 1/m at full lock, a 5.3 m turning radius
MAX_STEER_RATE = 500.       # deg/s of the steering wheel, as fast as the EPS turns it


@dataclass(frozen=True)
class SteerParams:
  lat_accel_factor: float = 1.991   # m/s^2 of lateral acceleration at full torque, before friction
  friction: float = 0.196           # m/s^2, the steering does not move until the torque change overcomes this
  delay: float = 0.12               # s, pure delay from command to motor torque (openpilot's steerActuatorDelay for this car)
  tau: float = 0.20                 # s, lag of the car's response to motor torque
  eps_tau: float = 0.03             # s, the motor torque the EPS reports follows the command almost at once
  low_speed: float = 3.0            # m/s, below this the same torque does not give more curvature


STEER_NOMINAL = SteerParams()
STEER_WEAK = replace(STEER_NOMINAL, lat_accel_factor=1.991 * 0.8, friction=0.196 * 1.5)   # heavier steering than openpilot assumes
STEER_SLOW = replace(STEER_NOMINAL, delay=0.20, tau=0.35)                                  # slower steering than openpilot assumes


class SimulatedCorollaLat(SimulatedCorolla):
  def __init__(self, CP, v0: float = 0.0, plant_params: PlantParams = NOMINAL, driver=None, steer_params: SteerParams = STEER_NOMINAL, **kwargs):
    super().__init__(v0, plant_params, driver, **kwargs)
    self.sp = steer_params
    self.VM = VehicleModel(CP)
    self.eps_scale = EPS_SCALE[CAR.TOYOTA_COROLLA_TSS2] / 100.
    self.steer_request = False
    self.motor_torque = 0.0     # command units
    n = int(round(steer_params.delay / DT_CTRL)) + 1
    self.torque_delay: deque[float] = deque([0.0] * n, maxlen=n)
    self.lat_accel = 0.0        # m/s^2, positive to the left
    self.curvature = 0.0        # 1/m, positive to the left
    self.steer_angle_deg = 0.0  # steering wheel, positive to the left
    self.steer_rate_deg = 0.0
    self.driver_torque = 0.0
    # pose of the rear axle in the world
    self.x = 0.0
    self.y = 0.0
    self.heading = 0.0

  def receive(self, sendcan: list[CanData], now_nanos: int) -> None:
    super().receive(sendcan, now_nanos)
    self.steer_request = bool(self.pcm_rx.vl["STEERING_LKA"]["STEER_REQUEST"])

  def step(self, grade: float = 0.0) -> None:
    sp = self.sp
    v0 = self.plant.v
    super().step(grade)
    v = self.plant.v

    # EPS: the motor follows the command while LKA is requested and the PCM has cruise engaged
    cmd = self.steer_torque_cmd if (self.steer_request and self.cruise_active) else 0.0
    cmd = min(max(cmd, -STEER_MAX), STEER_MAX)
    self.motor_torque += DT_CTRL / max(sp.eps_tau, DT_CTRL) * (cmd - self.motor_torque)
    self.torque_delay.append(self.motor_torque)
    torque = self.torque_delay[0] / STEER_MAX

    # torque -> lateral acceleration, through the friction band the steering has to be pushed out of first.
    # The state that is kept from one tick to the next is the steering angle: when the car slows down in a curve the
    # curvature stays and the lateral acceleration drops, not the other way around
    u = sp.lat_accel_factor * torque
    v_eff = max(v, sp.low_speed)
    lat_accel = self.curvature * v_eff ** 2
    target = min(max(lat_accel, u - sp.friction), u + sp.friction)
    lat_accel += DT_CTRL / sp.tau * (target - lat_accel)
    curvature = min(max(lat_accel / v_eff ** 2, -MAX_CURVATURE), MAX_CURVATURE)

    angle = math.degrees(self.VM.get_steer_from_curvature(curvature, max(v, 0.1), 0.0))
    if v < 0.1:
      angle = self.steer_angle_deg    # LKA torque does not turn the wheels of a stopped car
    max_step = MAX_STEER_RATE * DT_CTRL
    angle = min(max(angle, self.steer_angle_deg - max_step), self.steer_angle_deg + max_step)
    self.steer_rate_deg = (angle - self.steer_angle_deg) / DT_CTRL
    self.steer_angle_deg = angle
    self.curvature = self.VM.calc_curvature(math.radians(angle), max(v, 0.1), 0.0)
    self.lat_accel = self.curvature * v ** 2

    # where that takes the car: the rear axle follows the curvature without slip
    ds = 0.5 * (v0 + v) * DT_CTRL
    self.heading += ds * self.curvature
    self.x += ds * math.cos(self.heading)
    self.y += ds * math.sin(self.heading)

  def can_frames(self) -> list[CanData]:
    frames = super().can_frames()
    mk = self.packer.make_can_msg
    coarse = math.trunc(self.steer_angle_deg / 1.5) * 1.5
    lat = [
      mk("STEER_ANGLE_SENSOR", 0, {"STEER_ANGLE": coarse, "STEER_FRACTION": self.steer_angle_deg - coarse, "STEER_RATE": self.steer_rate_deg}),
      # the accurate angle sensor never reads exactly zero on a real car, and CarState waits for a non-zero value
      mk("STEER_TORQUE_SENSOR", 0, {"STEER_TORQUE_EPS": self.motor_torque / self.eps_scale, "STEER_TORQUE_DRIVER": self.driver_torque,
                                    "STEER_ANGLE": self.steer_angle_deg if abs(self.steer_angle_deg) > 0.03 else 0.0573,
                                    "STEER_ANGLE_INITIALIZING": 0}),
    ]
    replaced = {addr for addr, _, _ in lat}
    return [f for f in frames if f.address not in replaced] + [CanData(addr, dat, bus) for addr, dat, bus in lat]

