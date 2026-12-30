"""
Closed loop longitudinal simulation for a TSS2 Corolla / Corolla Altis 1.8 gas.

Everything that runs on the device is the real code: LongitudinalPlanner (lead MPC, cruise law), LongControl,
radard's lead Kalman filter, the car's speed Kalman filter and the Toyota CarController that builds ACC_CONTROL.
Only the car itself (plant.py) and the world (a lead vehicle, the road grade) are simulated.
"""
import importlib
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np

from opendbc.car import structs
from opendbc.car.toyota.carcontroller import CarController
from opendbc.car.toyota.carstate import CarState
from opendbc.car.toyota.interface import CarInterface
from opendbc.car.toyota.values import CAR, DBC
from opendbc.sunnypilot.car.toyota.values import ToyotaFlagsSP
from openpilot.cereal import custom, log
from openpilot.common.constants import ACCELERATION_DUE_TO_GRAVITY, CV
from openpilot.common.realtime import DT_CTRL, DT_MDL
from openpilot.selfdrive.controls.lib.longcontrol import LongControl
from openpilot.selfdrive.controls.lib.longitudinal_planner import LongitudinalPlanner
from openpilot.selfdrive.controls.radard import KalmanParams, RADAR_TO_CAMERA, Track
from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.sunnypilot.tools.altis_sim.plant import LongPlant, PlantParams

car = structs.car
PLATFORM = CAR.TOYOTA_COROLLA_TSS2
MDL_DECIMATION = round(DT_MDL / DT_CTRL)
LEAD_T_IDXS = np.asarray(ModelConstants.LEAD_T_IDXS)
T_IDXS = list(ModelConstants.T_IDXS)
WHEEL_SPEED_LSB = 0.01 * CV.KPH_TO_MS
GVC_DELAY = 0.12  # s, VSC1S07.GVC trails the wheel speed derivative by this much in the logs
GVC_LSB = 0.04


@dataclass
class Scenario:
  name: str
  duration: float
  v0: float                                    # ego speed at t=0
  v_cruise: float | np.ndarray                 # set speed, m/s (scalar or one value per 10 ms)
  lead_v: np.ndarray | None = None             # lead speed per 10 ms, None for no lead
  lead_d0: float = 50.0                        # initial gap to the lead, m
  lead_visible_from: float = 0.0               # s, lead is not seen before this (cut-ins)
  lead_visible_until: float = float("inf")     # s, lead is gone after this (it left the lane)
  lead_gap_at_visible: float | None = None     # m, place the lead this far ahead at the moment it appears
  grade: np.ndarray | float = 0.0              # g*sin(pitch) per 10 ms, positive uphill
  personality: int = log.LongitudinalPersonality.standard
  tags: tuple = ()

  def at(self, arr: np.ndarray | float, i: int) -> float:
    return float(arr[min(i, len(arr) - 1)]) if isinstance(arr, np.ndarray) else float(arr)


@dataclass
class Config:
  """what is being compared: car params overrides and controller options"""
  name: str = "stock"
  tss2_smooth: bool = False
  light_hold: bool = False                     # ToyotaFlagsSP.LIGHT_STANDSTILL_HOLD
  cp: dict = field(default_factory=dict)       # CarParams fields to override, e.g. {"longitudinalActuatorDelay": 0.3}
  patches: dict = field(default_factory=dict)  # "module:attr" -> value, applied for the duration of a run
  radar_delay: float = 0.10                    # s, age of the lead measurement the planner sees
  radar_noise_d: float = 0.05                  # m, std of the radar range noise (on top of its 0.04 m resolution)
  radar_noise_v: float = 0.05                  # m/s, std of the radar relative speed noise (on top of 0.025 m/s resolution)
  lead_foresight: bool = False                 # True: the driving model knows the lead's future (upstream test default)


@contextmanager
def patched(patches: dict):
  """temporarily replace module level constants, used to try a tune before it is written into the code"""
  saved = []
  try:
    for key, value in patches.items():
      mod_name, attr = key.split(":")
      mod = importlib.import_module(mod_name)
      saved.append((mod, attr, getattr(mod, attr)))
      setattr(mod, attr, value)
    yield
  finally:
    for mod, attr, value in reversed(saved):
      setattr(mod, attr, value)


def get_car_params(cfg: Config):
  CP = CarInterface.get_non_essential_params(PLATFORM)
  CP_SP = CarInterface.get_non_essential_params_sp(CP, PLATFORM)
  if cfg.tss2_smooth:
    CP_SP.flags |= ToyotaFlagsSP.TSS2_SMOOTH.value
  if cfg.light_hold:
    CP_SP.flags |= ToyotaFlagsSP.LIGHT_STANDSTILL_HOLD.value
  for k, v in cfg.cp.items():
    obj, *path = k.split(".")
    target = CP
    for p in ([obj] + path)[:-1]:
      target = getattr(target, p)
    setattr(target, ([obj] + path)[-1], v)
  return CP, CP_SP


class ClosedLoop:
  def __init__(self, scenario: Scenario, cfg: Config | None = None, plant_params: PlantParams | None = None, seed: int = 0):
    self.sc = scenario
    self.cfg = cfg or Config()
    self.rng = np.random.default_rng(seed)
    self.plant = LongPlant(plant_params, v0=scenario.v0)
    self.plant.c = scenario.at(scenario.grade, 0)  # start in equilibrium with the grade, the PCM has already compensated it
    with patched(self.cfg.patches):
      self.CP, self.CP_SP = get_car_params(self.cfg)
      self.planner = LongitudinalPlanner(self.CP, self.CP_SP, init_v=scenario.v0)
      self.loc = LongControl(self.CP, self.CP_SP)
      self.cc = CarController(DBC[PLATFORM], self.CP, self.CP_SP)
      self.cs = CarState(self.CP, self.CP_SP)  # only its wheel speed Kalman filter is used
    self.cs.v_ego_kf.set_x([[scenario.v0], [0.0]])

    self.track = None
    self.n = round(scenario.duration / DT_CTRL)
    self.a_hist = deque([0.0] * (round(GVC_DELAY / DT_CTRL) + 1), maxlen=round(GVC_DELAY / DT_CTRL) + 1)
    self.lead_hist = deque(maxlen=round(self.cfg.radar_delay / DT_MDL) + 1)

    # lead trajectory, extended so the "driving model" can look ahead when foresight is on
    self.lead_v: np.ndarray | None = None  # None for no lead
    self.lead_x = self.lead_a = np.zeros(0)
    if scenario.lead_v is not None:
      extra = round(LEAD_T_IDXS[-1] / DT_CTRL) + 1
      lv = np.asarray(scenario.lead_v, dtype=float)
      lv = np.concatenate([lv[:self.n + 1], np.full(max(0, self.n + 1 + extra - len(lv)), lv[min(len(lv) - 1, self.n)])])
      self.lead_v = lv
      self.lead_x = scenario.lead_d0 + np.concatenate([[0.0], np.cumsum(0.5 * (lv[1:] + lv[:-1]) * DT_CTRL)])
      self.lead_a = np.gradient(lv, DT_CTRL)

    self.lead_placed = False
    self.a_target = 0.0
    self.should_stop = False
    self.has_lead = False
    self.accel_cmd = 0.0
    self.permit_braking = True

  # *** sensors ***
  def _car_state(self, i):
    v_true, a_true = self.plant.v, self.plant.a
    v_raw = round(v_true / WHEEL_SPEED_LSB) * WHEEL_SPEED_LSB
    v_ego, a_ego = self.cs.update_speed_kf(v_raw)
    self.a_hist.append(a_true)
    gvc = round(self.a_hist[0] / GVC_LSB) * GVC_LSB
    out = car.CarState.new_message(vEgo=float(v_ego), aEgo=float(a_ego), vEgoRaw=float(v_raw), standstill=bool(v_true <= 0.0),
                                   vCruise=float(self.sc.at(self.sc.v_cruise, i) * CV.MS_TO_KPH),
                                   vCruiseCluster=float(self.sc.at(self.sc.v_cruise, i) * CV.MS_TO_KPH))
    out.cruiseState.enabled = True
    out.cruiseState.available = True
    return out.as_reader(), gvc

  def _lead_now(self, i):
    """true gap/speeds of the lead, None when there is none in view"""
    t = i * DT_CTRL
    if self.lead_v is None or t < self.sc.lead_visible_from or t >= self.sc.lead_visible_until:
      return None
    if self.sc.lead_gap_at_visible is not None and not self.lead_placed:
      self.lead_x = self.lead_x + (self.plant.x + self.sc.lead_gap_at_visible - self.lead_x[i])
      self.lead_placed = True
    return float(self.lead_x[i] - self.plant.x), float(self.lead_v[i]), i

  # *** 20 Hz: radard + plannerd ***
  def _plan(self, i, CS):
    self.lead_hist.append(self._lead_now(i))
    meas = self.lead_hist[0]
    radar = log.RadarState.new_message()
    model = log.ModelDataV2.new_message()
    leads = model.init('leadsV3', len(ModelConstants.LEAD_T_OFFSETS))
    self.has_lead = meas is not None
    if meas is not None:
      d_rel, v_lead_true, i_meas = meas
      # what the radar reports: range and relative speed, noisy and quantized. radard adds the ego speed back
      d_rel = max(0.0, round((d_rel + self.rng.normal(0.0, self.cfg.radar_noise_d)) / 0.04) * 0.04)
      v_rel = round((v_lead_true - self.plant.v + self.rng.normal(0.0, self.cfg.radar_noise_v)) / 0.025) * 0.025
      v_lead = v_rel + CS.vEgo
      if self.track is None:
        self.track = Track(0, v_lead, KalmanParams(DT_MDL))
      self.track.update(d_rel, 0.0, v_rel, v_lead)
      lead = log.RadarState.LeadData.new_message(**self.track.get_RadarState(1.0))
      radar.leadOne = lead
      radar.leadTwo = lead

      if self.cfg.lead_foresight:
        assert self.lead_v is not None
        fut = i_meas + (LEAD_T_IDXS / DT_CTRL).astype(int)
        fx = (self.lead_x[fut] - self.lead_x[i_meas] + d_rel + RADAR_TO_CAMERA).tolist()
        fv, fa = self.lead_v[fut].tolist(), self.lead_a[fut].tolist()
      else:
        # the model only extrapolates what it sees now
        a0 = self.track.aLeadK
        fa_arr = a0 * np.exp(-LEAD_T_IDXS / 1.5)
        fv_arr = np.clip(v_lead + a0 * 1.5 * (1.0 - np.exp(-LEAD_T_IDXS / 1.5)), 0.0, None)
        fx = (d_rel + RADAR_TO_CAMERA + v_lead * LEAD_T_IDXS).tolist()
        fv, fa = fv_arr.tolist(), fa_arr.tolist()
      for j, ml in enumerate(leads):
        ml.prob = 1.0
        ml.probTime = ModelConstants.LEAD_T_OFFSETS[j]
        ml.t = ModelConstants.LEAD_T_IDXS
        ml.x, ml.v, ml.a = fx, fv, fa
    else:
      self.track = None
      for j, ml in enumerate(leads):
        ml.prob = 0.0
        ml.probTime = ModelConstants.LEAD_T_OFFSETS[j]
        ml.t = ModelConstants.LEAD_T_IDXS
        ml.x = ml.v = ml.a = [0.0] * len(ModelConstants.LEAD_T_IDXS)

    # the end to end policy is not simulated, it asks for a bit more so the lead and cruise policies decide
    model.action.desiredAcceleration = float(self.planner.output_a_target + 0.5)
    # a straight road at the current speed, enough for the parts of the planner that read the model's path
    model.position.t = model.velocity.t = model.orientationRate.t = T_IDXS
    model.position.x = (CS.vEgo * np.asarray(T_IDXS)).tolist()
    model.velocity.x = [float(CS.vEgo)] * len(T_IDXS)
    model.orientationRate.z = [0.0] * len(T_IDXS)

    sm = {
      'radarState': radar.as_reader(),
      'modelV2': model.as_reader(),
      'carState': CS,
      'controlsState': log.ControlsState.new_message(longControlState=self.loc.long_control_state).as_reader(),
      'selfdriveState': log.SelfdriveState.new_message(personality=self.sc.personality, enabled=True).as_reader(),
      'vehicleParameters': log.VehicleParameters.new_message().as_reader(),
      'carControl': car.CarControl.new_message(enabled=True).as_reader(),
      'carStateSP': custom.CarStateSP.new_message().as_reader(),
      'liveMapDataSP': custom.LiveMapDataSP.new_message().as_reader(),
      'gpsLocation': log.GpsLocationData.new_message().as_reader(),
    }
    # the vision turn controller divides by the planned lateral accel, which is zero for a car standing on a straight road
    with np.errstate(divide="ignore", invalid="ignore"):
      self.planner.update(sm)
    self.a_target = float(self.planner.output_a_target)
    self.should_stop = bool(self.planner.output_should_stop)

  # *** 100 Hz: controlsd + card ***
  def _control(self, i, CS, gvc, grade):
    limits = CarInterface.get_pid_accel_limits(self.CP, self.CP_SP, CS.vEgo, CS.vCruise * CV.KPH_TO_MS)
    accel = float(self.loc.update(True, CS, self.a_target, self.should_stop, limits))

    CC = car.CarControl.new_message(enabled=True, longActive=True, latActive=False)
    CC.actuators.accel = accel
    CC.actuators.longControlState = self.loc.long_control_state
    CC.hudControl.leadVisible = self.has_lead
    CC.hudControl.leadDistanceBars = int(self.sc.personality) + 1
    CC.orientationNED = [0.0, float(np.arcsin(np.clip(grade / ACCELERATION_DUE_TO_GRAVITY, -1, 1))), 0.0]

    cs = SimpleNamespace(out=CS, gvc=gvc, pcm_acc_status=8, acc_type=1, pcm_follow_distance=4 - (int(self.sc.personality) + 1),
                         lkas_hud={}, secoc_synchronization=None)
    self.cc.update(CC.as_reader(), structs.CarControlSP(), cs, i * 10_000_000)
    if (self.cc.frame - 1) % 3 == 0:
      self.accel_cmd = float(self.cc.accel)
      self.permit_braking = bool(self.cc.permit_braking)
    return accel

  def run(self):
    with patched(self.cfg.patches):
      return self._run()

  def _run(self):
    n = self.n
    log_ = {k: np.zeros(n) for k in ("t", "x", "v", "a", "v_ego", "a_ego", "a_target", "accel", "cmd", "permit_braking", "should_stop",
                                     "long_state", "gap", "lead_v", "v_cruise", "grade")}
    log_["gap"][:] = np.nan
    log_["lead_v"][:] = np.nan
    for i in range(n):
      grade = self.sc.at(self.sc.grade, i)
      CS, gvc = self._car_state(i)
      if i % MDL_DECIMATION == 0:
        self._plan(i, CS)
      accel = self._control(i, CS, gvc, grade)

      for k, v in (("t", i * DT_CTRL), ("x", self.plant.x), ("v", self.plant.v), ("a", self.plant.a), ("v_ego", CS.vEgo), ("a_ego", CS.aEgo),
                   ("a_target", self.a_target), ("accel", accel), ("cmd", self.accel_cmd), ("permit_braking", self.permit_braking),
                   ("should_stop", self.should_stop), ("long_state", int(self.loc.long_control_state)),
                   ("v_cruise", self.sc.at(self.sc.v_cruise, i)), ("grade", grade)):
        log_[k][i] = v
      lead = self._lead_now(i)
      if lead is not None:
        log_["gap"][i], log_["lead_v"][i] = lead[0], lead[1]

      self.plant.step(self.accel_cmd, self.permit_braking, False, grade)
    return log_
