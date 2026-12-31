"""
Closed-loop longitudinal simulation of a non-hybrid Corolla TSS2 running this exact software.

Everything between perception and the CAN bus is the real code:

  radar points + model leads --> radard (real RadarD, real vision/radar matching)
                             --> LongitudinalPlanner (real planner, real acados MPC)
                             --> LongControl (real)
                             --> Toyota CarController (real, builds real CAN frames)
                             --> panda safety (real C code, every frame must be allowed)
                             --> virtual PCM + vehicle (plant.py, fitted to real cars)
                             --> CAN frames --> Toyota CarState (real parser) --> back to the top

What is NOT simulated: the camera and the driving model. A scenario states what the model and the radar report
about another road user (seen as a lead or not, when, how accurately). The results therefore answer
"given this perception, does the car stop in time", not "will the model see it".
"""
import os
from contextlib import contextmanager
from dataclasses import dataclass, field
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np

from opendbc.car import DT_CTRL, structs
from opendbc.car.can_definitions import CanData
from opendbc.car.toyota.interface import CarInterface
from opendbc.car.toyota.values import CAR
from opendbc.safety import ALTERNATIVE_EXPERIENCE
from opendbc.safety.tests.libsafety import libsafety_py
from opendbc.sunnypilot.car.interfaces import setup_interfaces
from opendbc.sunnypilot.car.toyota.values import ToyotaFlagsSP
from openpilot.cereal import custom, log
from openpilot.common.hardware import PC
from openpilot.common.params import Params
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.car.cruise import V_CRUISE_UNSET
from openpilot.selfdrive.controls.lib.longcontrol import LongControl, LongCtrlState
from openpilot.selfdrive.controls.lib.longitudinal_planner import LongitudinalPlanner
from openpilot.selfdrive.controls.radard import _LEAD_ACCEL_TAU, RADAR_TO_CAMERA, RadarD
from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.sunnypilot.selfdrive.controls.lib.speed_limit import speed_limit_resolver
from openpilot.tools.corolla_sil.plant import NOMINAL, PlantParams
from openpilot.tools.corolla_sil.simulated_car import Driver, SimulatedCorolla

LEAD_T = np.asarray(ModelConstants.LEAD_T_IDXS)
PLAN_T = np.asarray(ModelConstants.T_IDXS)
VISION_LATENCY = 0.2  # s, age of what the model knows about a lead's speed
GPS_FIX = log.GpsLocationData(hasFix=True, unixTimestampMillis=1_800_000_000_000)  # a fix carries wall-clock time, here some day in 2027
MODEL_DECIMATION = int(round(DT_MDL / DT_CTRL))
CAR_LENGTH = 4.63  # m, 12th generation Corolla sedan


@contextmanager
def isolated_params():
  """Confine settings and logs to a new directory. Never clean up a caller's log root."""
  if not PC:
    raise RuntimeError("Desktop simulation only")
  with TemporaryDirectory() as root, patch.dict(os.environ, PARAMS_ROOT=root, LOG_ROOT=os.path.join(root, "logs"), OPENPILOT_PREFIX="sil"):
    yield


@dataclass(eq=False)
class Target:
  """Another road user that is, or ends up, in the ego path."""
  x0: float = 0.0                             # m, gap to the ego front bumper at t=0
  speed: tuple[list[float], list[float]] = ([0.0], [0.0])  # (breakpoints s, speeds m/s), interpolated
  appear_at: float = 0.0                      # s, when it enters the path (cut-in, pedestrian stepping out, ...)
  gap_at_appear: float | None = None          # m, gap at that moment instead of x0, wherever the ego car is by then
  y: float = 0.0                              # m, lateral offset from the ego path, left positive
  radar: bool = True                          # the radar returns a track for it
  radar_range: float = 160.                   # m
  radar_delay: float = 0.3                    # s in the path and in range until the radar reports a track
  vision_prob: float = 1.0                    # the model's lead probability once it has picked it up, 0 = never a lead
  vision_range: float = 110.                  # m
  vision_delay: float = 0.3                   # s in the path and in range until the model reports it as a lead
  vision_speed_error: float = 0.0             # m/s the model is off on the lead's speed
  label: str = "lead"

  def v(self, t: float) -> float:
    return float(np.interp(t, self.speed[0], self.speed[1]))

  def travelled(self, t: float) -> float:
    """distance covered between 0 and t"""
    bp = np.unique(np.concatenate([[0.0], np.clip(self.speed[0], 0.0, t), [t]]))
    return float(np.trapezoid([self.v(x) for x in bp], bp))


@dataclass
class Scenario:
  name: str
  duration: float
  v0: float = 0.0
  set_speed_kph: float = 100.
  targets: list[Target] = field(default_factory=list)
  grade: tuple[list[float], list[float]] = ([0.0], [0.0])  # (breakpoints s, rad), positive uphill
  curvature: tuple[list[float], list[float]] = ([0.0], [0.0])  # (distance along the road m, 1/m)
  speed_limits: tuple[list[float], list[float]] | None = None  # (where each limit starts m, km/h), as the map knows them
  params: dict = field(default_factory=dict)  # settings on the device, e.g. {"SpeedLimitMode": 3}
  driver: Driver | None = None
  personality: int = log.LongitudinalPersonality.standard
  model_foresees: bool = False                # the model knows what a lead will do next instead of extrapolating what it does now
  e2e_brakes_for_targets: bool = False        # the end-to-end policy itself slows for the targets, like a person would
  e2e_accel: tuple[list[float], list[float]] | None = None  # scripted model accel request, overrides the above
  force_decel: bool = False
  stock_aeb_window: tuple[float, float] | None = None  # report PCS braking on CAN only; no physical arbitration model


@dataclass
class Result:
  scenario: str
  t: np.ndarray
  cols: dict[str, np.ndarray]
  sources: list[str]    # which part of the planner set the acceleration target, per tick
  collided: bool
  collision_speed: float
  min_gap: float
  stop_gap: float | None
  max_decel: float
  max_jerk: float
  blocked_tx: int
  disengagements: list
  fcw: bool
  can_invalid: int      # ticks on which the real CarState rejected the virtual car's CAN
  safety_invalid: int   # seconds in which panda's own RX checks (checksum, counter, rate) were not satisfied

  def summary(self) -> str:
    out = f"{self.scenario}: "
    out += f"COLLISION at {self.collision_speed * 3.6:.0f} km/h" if self.collided else f"min gap {self.min_gap:.1f} m"
    if self.stop_gap is not None and not self.collided:
      out += f", stopped {self.stop_gap:.1f} m short"
    out += f", peak decel {self.max_decel:.2f} m/s^2, peak jerk {self.max_jerk:.1f} m/s^3"
    if self.fcw:
      out += ", FCW"
    if self.blocked_tx:
      out += f", {self.blocked_tx} CAN frames BLOCKED by panda safety"
    return out


class SimSM(dict):
  """The few SubMaster attributes radard reads, on top of a dict of messages."""
  def __init__(self, frame: int, now_nanos: int, **msgs):
    super().__init__(**msgs)
    self.seen = dict.fromkeys(msgs, True)
    self.recv_frame = dict.fromkeys(msgs, frame)
    self.logMonoTime = dict.fromkeys(msgs, now_nanos)

  def all_checks(self, service_list=None) -> bool:
    return True


class ClosedLoop:
  def __init__(self, scenario: Scenario, plant: PlantParams = NOMINAL, tss2_smooth: bool = False, acc_type: int = 1,
               low_speed_lockout: bool = False, light_standstill_hold: bool = True):
    self.sc = scenario
    driver = scenario.driver or Driver(set_speed_kph=scenario.set_speed_kph)
    self.car = SimulatedCorolla(scenario.v0, plant, driver, acc_type=acc_type, low_speed_lockout=low_speed_lockout)

    # fingerprint the virtual car the way card does it, from the CAN it puts on the bus
    fingerprint: dict[int, dict[int, int]] = {i: {} for i in range(8)}
    for f in self.car.can_frames():
      fingerprint[f.src][f.address] = len(f.dat)
    self.CP = CarInterface.get_params(CAR.TOYOTA_COROLLA_TSS2, fingerprint, [], False, False, docs=False)
    self.CP_SP = CarInterface.get_params_sp(self.CP, CAR.TOYOTA_COROLLA_TSS2, fingerprint, [], False, False, docs=False)
    # the settings that change the car interface, applied by the code that applies them on the device.
    # Light Standstill Hold is on unless the owner turns it off, so that is what runs here unless a test asks otherwise
    setup_interfaces(CarInterface, self.CP, self.CP_SP, [{"ToyotaTSS2Smooth": str(int(tss2_smooth))},
                                                         {"ToyotaLightStandstillHold": str(int(light_standstill_hold))}])
    assert bool(self.CP_SP.flags & ToyotaFlagsSP.TSS2_SMOOTH) == tss2_smooth
    assert bool(self.CP_SP.flags & ToyotaFlagsSP.LIGHT_STANDSTILL_HOLD) == light_standstill_hold
    assert self.CP.openpilotLongitudinalControl and self.CP.carFingerprint == CAR.TOYOTA_COROLLA_TSS2

    self.params = Params()
    self.params_before = {k: self.params.get(k) for k in scenario.params}
    # The planner reads these values in its constructor. Queued writes race
    # that read and can also survive past the end of a short simulation.
    for k, v in scenario.params.items():
      self.params.put(k, v, block=True)

    self.CI = CarInterface(self.CP, self.CP_SP)
    self.RD = RadarD(self.CP, self.CP_SP, self.CP.radarDelay)
    self.planner = LongitudinalPlanner(self.CP, self.CP_SP, init_v=scenario.v0)
    self.LoC = LongControl(self.CP, self.CP_SP)

    # the real panda safety model, configured as on the device
    self.safety = libsafety_py.libsafety
    self.safety.set_current_safety_param_sp(self.CP_SP.safetyParam)
    cfg = self.CP.safetyConfigs[-1]
    assert self.safety.set_safety_hooks(cfg.safetyModel.raw, cfg.safetyParam) == 0
    self.safety.init_tests()
    self.safety.set_alternative_experience(ALTERNATIVE_EXPERIENCE.DEFAULT)

    self.can_log: list[tuple[int, list[CanData]]] | None = None   # set to [] to keep every CAN packet, as the device's log would
    self.track_ids: dict[Target, int] = {}
    self.radar_since: dict[Target, float] = {}
    self.vision_since: dict[Target, float] = {}
    self.x_ref: dict[Target, float] = {}
    self.vision_a_tau: dict[Target, float] = {}
    self.a_target = 0.0
    self.should_stop = False
    self.has_lead = False
    self.fcw = False
    self.plan_source = ""
    self.map_t = -1
    self.map_msg = custom.LiveMapDataSP()

  # *** perception: what radar and model report about the targets ***
  def _perceive(self, t: float, v_ego: float, a_ego: float, states: list):
    rr = structs.RadarData()
    points = []
    seen = []
    for tg, gap, v_t in states:
      if tg.radar and 0.0 < gap <= tg.radar_range:
        since = self.radar_since.setdefault(tg, t)
        if t >= since + tg.radar_delay:
          points.append(structs.RadarData.RadarPoint(trackId=self.track_ids.setdefault(tg, len(self.track_ids)), dRel=gap, yRel=tg.y, vRel=v_t - v_ego))
      if tg.vision_prob > 0.0 and 0.0 < gap <= tg.vision_range:
        since = self.vision_since.setdefault(tg, t)
        if t >= since + tg.vision_delay:
          seen.append((tg, gap, v_t))
    rr.points = points

    sc = self.sc
    model = log.ModelDataV2.new_message()
    # the model reports the nearest thing it considers a lead
    for j, lead in enumerate(model.init('leadsV3', len(ModelConstants.LEAD_T_OFFSETS))):
      lead.probTime = ModelConstants.LEAD_T_OFFSETS[j]
      lead.t = ModelConstants.LEAD_T_IDXS
      if seen:
        tg, gap, _ = min(seen, key=lambda st: st[1])
        lead.prob = tg.vision_prob
        if sc.model_foresees:
          # the model knows what the other road user is about to do (what upstream's own maneuver tests assume)
          xs = [tg.travelled(t + dt) - tg.travelled(t) for dt in LEAD_T]
          vs = [tg.v(t + dt) for dt in LEAD_T]
          accs = [(tg.v(t + dt + 0.05) - tg.v(t + dt)) / 0.05 for dt in LEAD_T]
        else:
          # the model knows no more than a tracker would: the lead's speed and acceleration a moment ago, and the longer
          # the lead has been braking or accelerating the longer it is expected to go on (the rule radard's own tracks use)
          v_now = tg.v(t - VISION_LATENCY)
          a_now = (v_now - tg.v(t - VISION_LATENCY - 0.3)) / 0.3
          tau = self.vision_a_tau[tg] = _LEAD_ACCEL_TAU if abs(a_now) < 0.5 else self.vision_a_tau.get(tg, _LEAD_ACCEL_TAU) * 0.9
          accs = (a_now * np.exp(-tau * LEAD_T ** 2 / 2)).tolist()
          fine = np.linspace(0.0, LEAD_T[-1], 101)
          v_fine = np.clip(v_now + np.cumsum(a_now * np.exp(-tau * fine ** 2 / 2)) * fine[1], 0.0, None)
          vs = np.interp(LEAD_T, fine, v_fine).tolist()
          xs = np.interp(LEAD_T, fine, np.cumsum(v_fine) * fine[1]).tolist()
        lead.x = [gap + RADAR_TO_CAMERA + x for x in xs]
        lead.v = [max(v + tg.vision_speed_error, 0.0) for v in vs]
        lead.a = accs
        lead.y = [-tg.y] * len(LEAD_T)
        lead.xStd = [max(0.08 * gap, 1.0)] * len(LEAD_T)
        lead.yStd = [0.5] * len(LEAD_T)
        lead.vStd = [1.0] * len(LEAD_T)
      else:
        lead.prob = 0.0
        lead.x = lead.v = lead.a = lead.y = [0.0] * len(LEAD_T)
        lead.xStd = lead.yStd = lead.vStd = [1.0] * len(LEAD_T)

    # end-to-end policy: by default it never slows on its own, so the lead policy has to do all the work
    if sc.e2e_accel is not None:
      e2e = float(np.interp(t, *sc.e2e_accel))
    elif sc.e2e_brakes_for_targets and states:
      # a person-like policy: brake as much as it takes to stop 4 m short, no more than 3 m/s^2
      _, gap, v_t = min(states, key=lambda st: st[1])
      need = max(v_ego - v_t, 0.0) ** 2 / (2 * max(gap - 4.0, 0.5))
      e2e = float(np.clip(-need if need > 0.3 else a_ego + 0.5, -3.0, 2.0))
    else:
      e2e = float(a_ego + 0.5)
    model.action.desiredAcceleration = e2e
    model.action.shouldStop = bool(sc.e2e_brakes_for_targets and states and v_ego < 0.3 and e2e < 0.1)

    # the plan that goes with that request, on the road's curvature
    v_plan = np.clip(v_ego + e2e * PLAN_T, 0.0, None)
    x_plan = np.concatenate([[0.0], np.cumsum(0.5 * (v_plan[1:] + v_plan[:-1]) * np.diff(PLAN_T))])
    curv = np.interp(self.car.plant.x + x_plan, *sc.curvature)
    model.position.t = model.velocity.t = model.orientationRate.t = PLAN_T.tolist()
    model.position.x = x_plan.tolist()
    model.velocity.x = np.maximum(v_plan, 1e-3).tolist()  # nor a speed of exactly zero
    model.orientationRate.z = (v_plan * curv + 1e-6).tolist()  # a real model never predicts a yaw rate of exactly zero
    return rr, model

  def _map_data(self, t: float):
    """what the map process published last: it runs at 1 Hz, so the data is up to a second old"""
    if int(t) != self.map_t:
      self.map_t, x = int(t), self.car.plant.x
      starts, limits = self.sc.speed_limits or ([], [])
      now = [v for s, v in zip(starts, limits, strict=True) if s <= x]
      ahead = [(s, v) for s, v in zip(starts, limits, strict=True) if s > x]
      self.map_msg = custom.LiveMapDataSP(speedLimitValid=bool(now), speedLimit=now[-1] / 3.6 if now else 0.0, speedLimitAheadValid=bool(ahead),
                                          speedLimitAhead=ahead[0][1] / 3.6 if ahead else 0.0, speedLimitAheadDistance=ahead[0][0] - x if ahead else 0.0)
    return self.map_msg, t - self.map_t

  def _frames(self, t: float) -> list[CanData]:
    window = self.sc.stock_aeb_window
    return self.car.can_frames(stock_aeb=window is not None and window[0] <= t < window[1])

  def _engaged(self, cs) -> bool:
    return bool(cs.cruiseState.enabled)

  def _set_alerts(self, cs, cc) -> None:
    """Optional event and HUD replay in desktop diagnostics."""

  def run(self) -> Result:
    try:
      # The resolver subtracts a monotonic timestamp to estimate distance driven since
      # the last map fix. Host scheduling pauses must not move the sign in a replay.
      clock = SimpleNamespace(monotonic=lambda: self.car.frame * DT_CTRL)
      with patch.object(speed_limit_resolver, "time", clock):
        return self._run()
    finally:
      for k, v in self.params_before.items():
        self.params.remove(k) if v is None else self.params.put(k, v, block=True)

  def _run(self) -> Result:
    sc = self.sc
    n = int(round(sc.duration / DT_CTRL))
    names = ("vEgo", "aEgo", "a_true", "v_true", "a_target", "accel_cmd", "pcm_cmd", "gap", "v_lead", "enabled", "long_state",
             "lead_present", "lead_radar", "should_stop", "permit_braking", "controls_allowed", "speed_limit", "x", "stock_aeb", "acc_sent",
             "can_valid", "acc_cut_in", "cancel_req")
    rec = {k: np.zeros(n) for k in names}
    blocked_tx = 0
    can_invalid = 0
    safety_invalid = 0
    sources: list[str] = []
    fcw_seen = False
    collided, collision_speed = False, 0.0
    CC_SP = structs.CarControlSP()
    radar_state = log.RadarState.new_message()

    for i in range(n):
      t = i * DT_CTRL
      now_nanos = int(t * 1e9)

      # car -> panda -> openpilot
      frames = self._frames(t)
      self.safety.set_timer(int(t * 1e6))
      for f in frames:
        self.safety.safety_rx_hook(libsafety_py.make_CANPacket(f.address, f.src, f.dat))
      if i % 100 == 0:
        self.safety.safety_tick()  # 1 Hz on the device
        safety_invalid += i > 0 and not self.safety.safety_config_valid()
      CS, _ = self.CI.update([(now_nanos, frames)])
      if i > 50:
        can_invalid += not CS.canValid
      enabled = self._engaged(CS)
      CS.vCruise = float(CS.cruiseState.speed * 3.6) if enabled else V_CRUISE_UNSET
      CS.vCruiseCluster = CS.vCruise

      # physical world, independent of what is perceived
      states = []
      for tg in sc.targets:
        if t >= tg.appear_at:
          if tg not in self.x_ref:
            self.x_ref[tg] = tg.x0 if tg.gap_at_appear is None else self.car.plant.x + tg.gap_at_appear - tg.travelled(t)
          states.append((tg, self.x_ref[tg] + tg.travelled(t) - self.car.plant.x, tg.v(t)))
      gap, v_lead = (min(states, key=lambda s: s[1])[1:]) if states else (np.nan, np.nan)
      if states and gap <= 0.0:
        collided, collision_speed = True, max(self.car.plant.v - v_lead, 0.0)
        for k in rec:
          rec[k] = rec[k][:i]
        break

      # 20 Hz: perception, radard, planner
      if i % MODEL_DECIMATION == 0:
        rr, model = self._perceive(t, CS.vEgo, CS.aEgo, states)
        radar_sm: Any = SimSM(i, now_nanos, carState=CS, modelV2=model)
        self.RD.update(radar_sm, rr)
        radar_state = self.RD.radar_state
        assert radar_state is not None
        long_active_plan = enabled and not CS.gasPressed
        map_msg, map_age = self._map_data(t)
        plan_sm = SimSM(i, now_nanos,
                        radarState=radar_state, modelV2=model, carState=CS,
                        controlsState=log.ControlsState(longControlState=self.LoC.long_control_state if long_active_plan else LongCtrlState.off,
                                                        forceDecel=sc.force_decel, curvature=float(np.interp(self.car.plant.x, *sc.curvature))),
                        selfdriveState=log.SelfdriveState(personality=sc.personality, enabled=enabled),
                        vehicleParameters=log.VehicleParameters(), carControl=structs.CarControl(enabled=enabled),
                        carStateSP=custom.CarStateSP(), liveMapDataSP=map_msg, gpsLocation=GPS_FIX, gpsLocationExternal=GPS_FIX)
        plan_sm.logMonoTime['liveMapDataSP'] = round((t - map_age) * 1e9)
        self.planner.update(plan_sm)
        self.a_target = float(self.planner.output_a_target)
        self.should_stop = bool(self.planner.output_should_stop)
        self.has_lead = bool(radar_state.leadOne.present or radar_state.leadTwo.present)
        self.plan_source = str(self.planner.mpc.source)
        fcw_seen |= bool(self.planner.fcw)

      # 100 Hz: controls and car controller
      long_active = enabled and not CS.gasPressed
      CC = structs.CarControl.new_message()
      CC.enabled = enabled
      CC.longActive = long_active
      CC.latActive = False
      limits = self.CI.get_pid_accel_limits(self.CP, self.CP_SP, CS.vEgo, CS.vCruise / 3.6)
      CC.actuators.accel = float(self.LoC.update(long_active, CS, self.a_target, self.should_stop, limits))
      CC.actuators.longControlState = self.LoC.long_control_state
      CC.orientationNED = [0.0, float(np.interp(t, *sc.grade)), 0.0]
      CC.hudControl.leadVisible = self.has_lead
      CC.hudControl.leadDistanceBars = int(sc.personality) + 1
      CC.cruiseControl.override = enabled and not long_active
      self._set_alerts(CS, CC)
      _, sendcan = self.CI.apply(CC.as_reader(), CC_SP, now_nanos)

      # openpilot -> panda -> car. panda drops anything its safety model does not allow
      allowed = []
      for addr, dat, bus in sendcan:
        if self.safety.safety_tx_hook(libsafety_py.make_CANPacket(addr, bus % 4, dat)):
          allowed.append(CanData(addr, dat, bus))
        else:
          blocked_tx += 1
      received_acc = self.car.receive(allowed, now_nanos)
      if self.can_log is not None:
        self.can_log.append((now_nanos, frames + [CanData(f.address, f.dat, f.src + 128) for f in allowed]))

      rec["stock_aeb"][i] = CS.stockAeb
      rec["acc_sent"][i] = received_acc
      rec["can_valid"][i] = CS.canValid
      rec["acc_cut_in"][i] = received_acc and self.car.pcm_rx.vl["ACC_CONTROL"]["ACC_CUT_IN"]
      rec["cancel_req"][i] = received_acc and self.car.cancel_req
      rec["vEgo"][i], rec["aEgo"][i] = CS.vEgo, CS.aEgo
      rec["a_true"][i], rec["v_true"][i] = self.car.plant.a, self.car.plant.v
      rec["a_target"][i], rec["accel_cmd"][i], rec["pcm_cmd"][i] = self.a_target, CC.actuators.accel, self.car.accel_cmd
      rec["gap"][i], rec["v_lead"][i] = gap, v_lead
      rec["enabled"][i], rec["long_state"][i] = enabled, int(self.LoC.long_control_state)
      rec["lead_present"][i], rec["lead_radar"][i] = radar_state.leadOne.present, radar_state.leadOne.radar
      rec["should_stop"][i], rec["permit_braking"][i] = self.should_stop, self.car.permit_braking
      rec["controls_allowed"][i] = self.safety.get_controls_allowed()
      rec["speed_limit"][i], rec["x"][i] = self.planner.resolver.speed_limit, self.car.plant.x
      sources.append(self.plan_source)

      self.car.step(float(np.interp(t, *sc.grade)))

    a = rec["a_true"]
    # jerk the occupants feel: 0.3 s moving average of the derivative, the stop tick itself excluded
    moving = rec["v_true"] > 0.3
    jerk = np.convolve(np.gradient(a, DT_CTRL), np.ones(30) / 30, mode="same") if len(a) > 30 else np.zeros(len(a))
    gaps = rec["gap"][~np.isnan(rec["gap"])]
    stopped = np.where(rec["v_true"] <= 0.0)[0]
    stop_gap = float(rec["gap"][stopped[0]]) if len(stopped) and not np.isnan(rec["gap"][stopped[0]]) else None
    return Result(scenario=sc.name, t=np.arange(len(a)) * DT_CTRL, cols=rec, sources=sources, collided=collided, collision_speed=collision_speed,
                  min_gap=0.0 if collided else float(gaps.min()) if len(gaps) else float("inf"), stop_gap=stop_gap,
                  max_decel=max(float(-a[moving].min()), 0.0) if moving.any() else 0.0,
                  max_jerk=float(np.abs(jerk[moving]).max()) if moving.any() else 0.0,
                  blocked_tx=blocked_tx, disengagements=list(self.car.disengage_reasons), fcw=fcw_seen, can_invalid=can_invalid,
                  safety_invalid=safety_invalid)


def run(scenario: Scenario, **kwargs) -> Result:
  return ClosedLoop(scenario, **kwargs).run()
