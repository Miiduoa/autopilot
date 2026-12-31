"""
A virtual Corolla TSS2 at the CAN level.

It puts the same messages on the powertrain bus (0) and camera bus (2) that the real car does, so the real
Toyota CarState parser and the real panda safety model run on them, and it reads openpilot's ACC_CONTROL from
sendcan the way the engine computer (PCM) would. Only the physics behind the bus is a model (see plant.py).

PCM behavior reproduced here was read off real logs (docs/altis/SIMULATION.md):
  - CRUISE_STATE is 0 when off and 8 when engaged, also while holding at a stop
  - the PCM stays engaged at a stop as long as openpilot keeps asking for a stop (RELEASE_STANDSTILL high)
  - CANCEL_REQ from openpilot, or the brake pedal, drops CRUISE_ACTIVE
  - cars whose camera reports ACC_TYPE 2 (sold without full speed range ACC) behaved the same under openpilot
    longitudinal in the logs: engaged from 2 m/s, and the hybrids among them held at a stop for 44 s and pulled
    away again. `low_speed_lockout=True` models the opposite, a PCM that drops out below 28 mph, for what-if runs.
"""
from dataclasses import dataclass, field

from opendbc.can import CANPacker, CANParser
from opendbc.car import DT_CTRL
from opendbc.car.can_definitions import CanData
from opendbc.car.common.conversions import Conversions as CV

from openpilot.tools.corolla_sil.plant import CorollaPlant, PlantParams, NOMINAL

DBC = "toyota_nodsu_pt_generated"
LOCKOUT_SPEED = 28. * CV.MPH_TO_MS  # dbc: "in low speed lockout, system would always disengage below 28mph"

CRUISE_OFF, CRUISE_ENGAGED = 0, 8


@dataclass
class Driver:
  """What the person in the seat does. Times in seconds."""
  engage_at: float = 0.5
  set_speed_kph: float = 100.
  brake_from: float | None = None   # presses the brake pedal from this time on
  brake_accel: float = -3.0         # m/s^2 while braking
  gas_window: tuple[float, float] | None = None
  gas_accel: float = 1.0
  blinker: int = 0                  # 1 left, 2 right
  events: list = field(default_factory=list)


class SimulatedCorolla:
  def __init__(self, v0: float = 0.0, plant_params: PlantParams = NOMINAL, driver: Driver | None = None,
               acc_type: int = 1, has_bsm: bool = True, low_speed_lockout: bool = False):
    self.plant = CorollaPlant(plant_params, v0)
    self.driver = driver or Driver()
    self.acc_type = acc_type
    self.low_speed_lockout = low_speed_lockout
    self.has_bsm = has_bsm
    self.packer = CANPacker(DBC)
    # the PCM listens to what openpilot sends on bus 0
    self.pcm_rx = CANParser(DBC, [("ACC_CONTROL", 33), ("STEERING_LKA", 100)], 0)

    self.t = 0.0
    self.frame = 0
    self.cruise_active = False
    self.main_on = True
    self.accel_cmd = 0.0
    self.permit_braking = False
    self.release_standstill = True
    self.cancel_req = False
    self.acc_cmd_seen = False
    self.steer_torque_cmd = 0.0
    self.brake_pressed = False
    self.gas_pressed = False
    self.lockout = False
    self.disengage_reasons: list[tuple[float, str]] = []

  # *** openpilot -> car ***
  def receive(self, sendcan: list[CanData], now_nanos: int) -> bool:
    frames = [CanData(addr, dat, bus) for addr, dat, bus in sendcan]
    updated = self.pcm_rx.update([(now_nanos, frames)])
    acc = self.pcm_rx.vl["ACC_CONTROL"]
    # Never pair a rejected or duplicate ACC transmission with an earlier, held value.
    if sum(addr == 0x343 and bus == 0 for addr, _, bus in frames) != int(0x343 in updated):
      raise RuntimeError(f"Ambiguous or invalid ACC_CONTROL at {now_nanos} ns")
    if 0x343 in updated:
      self.acc_cmd_seen = True
      self.accel_cmd = acc["ACCEL_CMD"]
      self.permit_braking = bool(acc["PERMIT_BRAKING"])
      self.release_standstill = bool(acc["RELEASE_STANDSTILL"])
      self.cancel_req = bool(acc["CANCEL_REQ"])
    self.steer_torque_cmd = self.pcm_rx.vl["STEERING_LKA"]["STEER_TORQUE_CMD"]
    return 0x343 in updated

  def _disengage(self, why: str) -> None:
    if self.cruise_active:
      self.disengage_reasons.append((self.t, why))
    self.cruise_active = False

  # *** physics and the PCM's cruise state machine ***
  def step(self, grade: float = 0.0) -> None:
    d = self.driver
    self.brake_pressed = d.brake_from is not None and self.t >= d.brake_from
    self.gas_pressed = d.gas_window is not None and d.gas_window[0] <= self.t < d.gas_window[1]

    self.lockout = self.low_speed_lockout and self.plant.v < LOCKOUT_SPEED
    if not self.cruise_active and self.t >= d.engage_at and not self.brake_pressed and not self.lockout \
       and not any(why != "lockout" for _, why in self.disengage_reasons):
      self.cruise_active = True
    if self.brake_pressed:
      self._disengage("brake")
    if self.cancel_req:
      self._disengage("cancel_req")
    if self.lockout:
      self._disengage("lockout")

    driver_accel = None
    if self.brake_pressed:
      driver_accel = d.brake_accel
    elif self.gas_pressed:
      driver_accel = d.gas_accel
    elif not self.cruise_active:
      # before engaging the driver holds the speed, after a disengagement the car coasts
      driver_accel = -(self.plant.coast_decel() + 0.1) if self.disengage_reasons else 0.0

    self.plant.step(self.accel_cmd, self.permit_braking, grade, driver_accel)
    self.t += DT_CTRL
    self.frame += 1

  # *** car -> openpilot ***
  def can_frames(self, *, stock_aeb: bool = False) -> list[CanData]:
    p = self.plant
    kph = p.v * CV.MS_TO_KPH
    mk = self.packer.make_can_msg
    engaged = self.cruise_active
    msgs = [
      mk("WHEEL_SPEEDS", 0, {f"WHEEL_SPEED_{w}": kph for w in ("FL", "FR", "RL", "RR")}),
      mk("STEER_ANGLE_SENSOR", 0, {"STEER_ANGLE": 0, "STEER_FRACTION": 0, "STEER_RATE": 0}),
      mk("STEER_TORQUE_SENSOR", 0, {"STEER_TORQUE_EPS": 0, "STEER_TORQUE_DRIVER": 0, "STEER_ANGLE": 0, "STEER_ANGLE_INITIALIZING": 0}),
      mk("EPS_STATUS", 0, {"LKA_STATE": 5 if engaged else 1, "LTA_STATE": 1, "TYPE": 1}),
      mk("PCM_CRUISE", 0, {"GAS_RELEASED": not self.gas_pressed, "CRUISE_ACTIVE": engaged, "ACCEL_NET": max(p.a_act, 0.0),
                           "CRUISE_STATE": CRUISE_ENGAGED if engaged else CRUISE_OFF}),
      mk("PCM_CRUISE_2", 0, {"MAIN_ON": self.main_on, "SET_SPEED": self.driver.set_speed_kph if engaged else 0,
                             "LOW_SPEED_LOCKOUT": 2 if self.lockout else 1, "PCM_FOLLOW_DISTANCE": 2, "ACC_FAULTED": 0}),
      mk("PCM_CRUISE_SM", 0, {"MAIN_ON": self.main_on, "CRUISE_CONTROL_STATE": 6 if engaged else 2,
                              "UI_SET_SPEED": self.driver.set_speed_kph, "TEMP_ACC_FAULTED": 0}),
      mk("BRAKE_MODULE", 0, {"BRAKE_PRESSED": self.brake_pressed, "BRAKE_PRESSURE": 30 if self.brake_pressed else 0}),
      mk("VSC1S07", 0, {"GVC": p.a}),
      mk("ESP_CONTROL", 0, {"TC_DISABLED": 0, "BRAKE_HOLD_ACTIVE": 0}),
      mk("GEAR_PACKET", 0, {"GEAR": 0, "DRIVE_ENGAGED": 1}),   # 0 is D
      mk("BODY_CONTROL_STATE", 0, {"PARKING_BRAKE": 0, "SEATBELT_DRIVER_UNLATCHED": 0}),
      mk("BODY_CONTROL_STATE_2", 0, {"UNITS": 1, "UI_SPEED": kph}),
      mk("LIGHT_STALK", 0, {"AUTO_HIGH_BEAM": 0}),
      mk("BLINKERS_STATE", 0, {"TURN_SIGNALS": self.driver.blinker or 3}),
      # the forward camera: openpilot learns ACC_TYPE from its ACC_CONTROL, and the factory AEB messages travel here
      mk("ACC_CONTROL", 2, {"ACC_TYPE": self.acc_type, "ACCEL_CMD": 0}),
      mk("PRE_COLLISION", 2, {"PRECOLLISION_ACTIVE": stock_aeb, "FORCE": -2000 if stock_aeb else 0}),
      mk("PCS_HUD", 2, {"FCW": 0}),
      mk("LKAS_HUD", 2, {"LDA_ON_MESSAGE": 0}),
      mk("RSA1", 2, {}),
      mk("RSA2", 2, {}),
    ]
    if self.has_bsm:
      msgs.append(mk("BSM", 0, {"L_ADJACENT": 0, "R_ADJACENT": 0}))
    return [CanData(addr, dat, bus) for addr, dat, bus in msgs]
