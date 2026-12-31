"""
Camera-in-the-loop simulation of a non-hybrid Corolla TSS2 running this exact software.

corolla_sil (the simulator next to this one) starts from what the driving model reports. This one starts from what the
cameras see, and closes the loop on steering as well:

  3D world (MetaDrive) --> two road camera images of a comma 3X
     --> the driving model shipped in this repo (real weights, real warp, real modeld code)
     --> radard, LongitudinalPlanner, controlsd's Controls with the lateral torque controller (all real)
     --> Toyota CarController (real) --> panda safety (real C code, every frame must be allowed)
     --> virtual PCM, EPS and vehicle (plant fitted to real cars, steering from opendbc's measured torque data)
     --> where the car is in the 3D world, and its CAN frames --> Toyota CarState (real) --> back to the top

So this answers two questions corolla_sil cannot: what the model does with a scene, and whether the car stays in its lane.

What it does NOT answer: what the model does with a REAL scene. The images are computer graphics: clean lane lines, no
glare, no rain, no night, a handful of 3D figures. The model was trained on real video. A behavior seen here is a lead
worth knowing about, not a measurement of the car on the road.
"""
import math
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, cast

import numpy as np

from opendbc.car import DT_CTRL, structs
from opendbc.car.can_definitions import CanData
from opendbc.car.structs import car
from opendbc.car.toyota.interface import CarInterface
from opendbc.car.toyota.values import CAR
from opendbc.safety import ALTERNATIVE_EXPERIENCE
from opendbc.safety.tests.libsafety import libsafety_py
from opendbc.sunnypilot.car.interfaces import setup_interfaces
from openpilot.cereal import custom, log
from openpilot.common.params import Params
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.car.cruise import V_CRUISE_UNSET
from openpilot.selfdrive.car.helpers import convert_to_capnp
from openpilot.selfdrive.controls.controlsd import Controls
from openpilot.selfdrive.controls.lib.drive_helpers import get_accel_from_plan
from openpilot.selfdrive.controls.lib.longitudinal_planner import CONTROL_N_T_IDX, LongitudinalPlanner
from openpilot.selfdrive.controls.radard import RadarD
from openpilot.tools.corolla_cil.car import STEER_MAX, STEER_NOMINAL, SimulatedCorollaLat, SteerParams
from openpilot.tools.corolla_cil.perception import Perception
from openpilot.tools.corolla_cil.world import CAMERA_TO_FRONT, CAMERA_TO_REAR_AXLE, CAR_WIDTH, World
from openpilot.tools.corolla_sil.plant import NOMINAL, PlantParams
from openpilot.tools.corolla_sil.simulated_car import Driver

MODEL_DECIMATION = int(round(DT_MDL / DT_CTRL))
ENGAGE_AT = 2.0            # s. On the device the model has been running for minutes before anyone engages; here it gets 2 s
CAR_LENGTH = 4.63          # m, 12th generation Corolla sedan
RADAR_RANGE = 160.         # m
RADAR_HALF_FOV = math.radians(10.)   # the long range beam of the TSS2 radar is narrow
VEHICLES = ("car", "small_car", "suv", "truck")


@dataclass(eq=False)
class Actor:
  """Another road user or object. Positions are relative to the center of the ego car's lane, d positive to the left."""
  name: str
  kind: str                                   # car, small_car, suv, truck, pedestrian, cyclist, cone, barrier, warning
  s0: float                                   # m along the route where its center is when its script starts
  d: tuple[list[float], list[float]] = ([0.0], [0.0])      # (s since its script started, lateral offset m)
  speed: tuple[list[float], list[float]] = ([0.0], [0.0])  # (s since its script started, speed along the road m/s)
  start_gap: float | None = None              # the script starts when the ego bumper is this close to s0; None: at t = 0
  hidden_until_start: bool = False            # not in the world at all before its script starts
  facing: float = 0.0                         # rad relative to the road direction, pi/2 faces left across the road
  radar: bool | None = None                   # the radar returns a track for it. None: vehicles do, everything else does not

  def __post_init__(self):
    self.t_start: float | None = None
    self.length = 0.0
    self.width = 0.0

  def state(self, t: float) -> tuple[float, float, float, float]:
    """(s, d, speed along the road, lateral speed) at time t"""
    if self.t_start is None:
      return self.s0, self.d[1][0], 0.0, 0.0
    tau = t - self.t_start
    bp = np.unique(np.concatenate([[0.0], np.clip(self.speed[0], 0.0, tau), [tau]]))
    s = self.s0 + float(np.trapezoid(np.interp(bp, *self.speed), bp))
    d = float(np.interp(tau, *self.d))
    d_dot = float(np.interp(tau + 0.05, *self.d) - d) / 0.05
    return s, d, float(np.interp(tau, *self.speed)), d_dot


@dataclass
class Scenario:
  name: str
  duration: float
  road: list[dict]                            # MetaDrive blocks, see world.straight() and world.curve()
  v0: float = 0.0
  set_speed_kph: float = 60.
  lanes: int = 2
  ego_lane: int = 1                           # 0 is the left lane
  s0: float = 12.                             # m, where the device is at t = 0
  d0: float = 0.0                             # m, initial offset from the lane center
  actors: list[Actor] = field(default_factory=list)
  driver: Driver | None = None
  blinker: tuple[float, float, int] | None = None      # (from s, to s, 1 left / 2 right)
  nudge: tuple[float, float, float] | None = None      # (from s, to s, driver torque), the nudge that confirms a lane change
  params: dict = field(default_factory=dict)  # settings on the device
  personality: int = log.LongitudinalPersonality.standard
  rpy_calib: tuple[float, float, float] = (0.0, 0.0, 0.0)
  note: str = ""


@dataclass
class Result:
  scenario: str
  t: np.ndarray
  cols: dict[str, np.ndarray]
  sources: list[str]
  actors: dict[str, dict[str, np.ndarray]]    # per actor: gap (bumper to its near side, m), clearance (lateral, m), its s, d, v
  collided: str | None
  collision_speed: float
  blocked_tx: int
  can_invalid: int
  disengagements: list
  fcw: bool
  frames: dict[float, np.ndarray]             # camera images kept for the report
  sent: dict[int, int] = field(default_factory=dict)   # CAN address -> how many frames openpilot sent to the car
  collision_t: float | None = None
  collision_side: bool = False                # it moved sideways into something that was next to it

  def summary(self) -> str:
    c = self.cols
    out = f"{self.scenario}: "
    if self.collided:
      out += f"HIT {self.collided} at {self.collision_speed * 3.6:.0f} km/h, "
    out += f"lane offset max {np.abs(c['d']).max():.2f} m rms {np.sqrt(np.mean(c['d'] ** 2)):.2f} m, "
    out += f"speed {c['v'].min() * 3.6:.0f}-{c['v'].max() * 3.6:.0f} km/h, peak decel {max(-c['a'].min(), 0.0):.2f} m/s^2, "
    out += f"steer saturated {c['saturated'].mean() * 100:.0f}% of the time"
    if self.fcw:
      out += ", FCW"
    if self.blocked_tx:
      out += f", {self.blocked_tx} CAN frames BLOCKED by panda safety"
    if self.disengagements:
      out += f", disengaged {self.disengagements}"
    return out


def apply_device_defaults(params: Params) -> None:
  """what the manager does at boot: every setting that was never touched gets its default value"""
  for k in params.all_keys():
    default = params.get_default_value(k)
    if default is not None and params.get(k) is None:
      params.put(k, default)


class SimSM(dict):
  """What Controls, RadarD and the planner read from a SubMaster, on top of a dict of messages."""
  def __init__(self, frame: int, now_nanos: int, **msgs):
    super().__init__(**msgs)
    self.frame = frame
    self.seen = defaultdict(lambda: True)
    self.updated = defaultdict(lambda: False)
    self.valid = defaultdict(lambda: True, lateralManeuverPlan=False, driverAssistance=False)
    self.recv_frame = defaultdict(lambda: frame)
    self.logMonoTime = defaultdict(lambda: now_nanos)

  def all_checks(self, service_list=None) -> bool:
    return True


class Capture:
  """A PubMaster that keeps the last message of each service instead of sending it."""
  def __init__(self):
    self.last: dict[str, Any] = {}

  def send(self, service: str, msg) -> None:
    self.last[service] = msg


class ClosedLoop:
  def __init__(self, scenario: Scenario, plant: PlantParams = NOMINAL, steer: SteerParams = STEER_NOMINAL, render_scale: int = 1,
               keep_frames: tuple[float, ...] = (), learned_steering: bool = False):
    self.sc = sc = scenario
    self.keep_frames = keep_frames
    self.world = World(sc.road, lanes=sc.lanes, render_scale=render_scale)
    self.route = self.world.route

    self.params = Params()
    self.params_before = {k: self.params.get(k) for k in sc.params}
    for k, v in sc.params.items():
      self.params.put(k, v)

    # the car interface, fingerprinted from the CAN the virtual car puts on the bus, the way card does it
    probe = SimulatedCorollaLat(CarInterface.get_non_essential_params(CAR.TOYOTA_COROLLA_TSS2), sc.v0, plant)
    fingerprint: dict[int, dict[int, int]] = {i: {} for i in range(8)}
    for f in probe.can_frames():
      fingerprint[f.src][f.address] = len(f.dat)
    self.CP = CarInterface.get_params(CAR.TOYOTA_COROLLA_TSS2, fingerprint, [], False, False, docs=False)
    self.CP_SP = CarInterface.get_params_sp(self.CP, CAR.TOYOTA_COROLLA_TSS2, fingerprint, [], False, False, docs=False)
    setup_interfaces(CarInterface, self.CP, self.CP_SP)   # applies the device settings that change the car interface
    assert self.CP.openpilotLongitudinalControl and self.CP.lateralTuning.which() == 'torque'
    self.CI = CarInterface(self.CP, self.CP_SP)

    driver = sc.driver or Driver(engage_at=ENGAGE_AT, set_speed_kph=sc.set_speed_kph)
    self.car = SimulatedCorollaLat(self.CP, sc.v0, plant, driver, steer)
    start = self.route.point(sc.s0, sc.ego_lane, sc.d0)
    self.car.heading = start.heading
    self.car.x = start.x - CAMERA_TO_REAR_AXLE * math.cos(start.heading)
    self.car.y = start.y - CAMERA_TO_REAR_AXLE * math.sin(start.heading)
    self.car.curvature = start.curvature
    self.car.steer_angle_deg = math.degrees(self.car.VM.get_steer_from_curvature(start.curvature, max(sc.v0, 0.1), 0.0))

    # controlsd, radard and the planner get their CarParams the way they do on the device
    self.params.put("CarParams", self.CP.to_bytes())
    self.params.put("CarParamsSP", convert_to_capnp(self.CP_SP).to_bytes())
    self.controls = Controls()
    self.controls.pm = cast(Any, Capture())
    self.RD = RadarD(self.CP, self.CP_SP, self.CP.radarDelay)
    self.planner = LongitudinalPlanner(self.CP, self.CP_SP, init_v=sc.v0)
    self.plan_pm = Capture()
    # torqued is not run here. On the device it learns the steering of the car over the first drives; `learned_steering`
    # is the state after that: the lateral controller and the curve speed limit both get the numbers of this plant
    self.torque_params = log.LateralTorqueParameters(useParams=False)
    if learned_steering:
      self.torque_params = log.LateralTorqueParameters(valid=True, useParams=True, latAccelFactorFiltered=steer.lat_accel_factor,
                                                       latAccelOffsetFiltered=0.0, frictionCoefficientFiltered=steer.friction)
      self.planner.steer_limit_speed.set_learned_steering(self.torque_params)   # what plannerd does when the message arrives
    self.perception = Perception(self.CP, sc.rpy_calib)

    # the real panda safety model, configured as on the device
    self.safety = libsafety_py.libsafety
    self.safety.set_current_safety_param_sp(self.CP_SP.safetyParam)
    cfg = self.CP.safetyConfigs[-1]
    assert self.safety.set_safety_hooks(cfg.safetyModel.raw, cfg.safetyParam) == 0
    self.safety.init_tests()
    self.safety.set_alternative_experience(ALTERNATIVE_EXPERIENCE.DEFAULT)

    for a in sc.actors:
      obj = self.world.add_actor(a.name, a.kind)
      a.length, a.width = float(obj.LENGTH), float(obj.WIDTH)
      a.t_start = 0.0 if a.start_gap is None else None
    self.track_ids: dict[str, int] = {}
    self.s_ego = sc.s0

  # *** the world ***
  def _camera(self) -> tuple[float, float]:
    c = self.car
    return c.x + CAMERA_TO_REAR_AXLE * math.cos(c.heading), c.y + CAMERA_TO_REAR_AXLE * math.sin(c.heading)

  def _update_world(self, t: float) -> list[tuple[Actor, float, float, float, float]]:
    """moves everything to where it is at time t, returns (actor, gap, lateral clearance, its speed, closing speed)"""
    sc = self.sc
    cx, cy = self._camera()
    self.world.place_ego(cx, cy, self.car.heading)
    self.s_ego, self.d_ego = self.route.project(cx, cy, self.s_ego, sc.ego_lane)
    out = []
    for a in sc.actors:
      if a.t_start is None and a.start_gap is not None and a.s0 - a.length / 2 - (self.s_ego + CAMERA_TO_FRONT) <= a.start_gap:
        a.t_start = t
      s, d, v, d_dot = a.state(t)
      p = self.route.point(s, sc.ego_lane, d)
      moving_across = abs(d_dot) > 0.2 and a.kind == "pedestrian"
      facing = (math.pi / 2 if d_dot > 0 else -math.pi / 2) if moving_across else a.facing
      self.world.place_actor(a.name, p.x, p.y, p.heading + facing, speed=max(abs(v), abs(d_dot)),
                             visible=not (a.hidden_until_start and a.t_start is None))
      along = a.length if abs(math.sin(facing)) < 0.7 else a.width   # how much road it takes up lengthwise
      across = a.width if abs(math.sin(facing)) < 0.7 else a.length
      gap = (s - along / 2) - (self.s_ego + CAMERA_TO_FRONT)
      clearance = abs(d - self.d_ego) - (across + CAR_WIDTH) / 2
      out.append((a, gap, clearance, v, self.car.plant.v - v))
    return out

  def _radar(self, states) -> structs.RadarData:
    """the tracks a TSS2 radar would report: vehicles in its beam, and whatever the scenario says reflects"""
    rr = structs.RadarData()
    points = []
    c = self.car
    cx, cy = self._camera()
    for a, _, _, v, _ in states:
      reflects = a.kind in VEHICLES if a.radar is None else a.radar
      if not reflects or (a.hidden_until_start and a.t_start is None):
        continue
      s, d, _, _ = a.state(self.t)
      p = self.route.point(s, self.sc.ego_lane, d)
      dx, dy = p.x - cx, p.y - cy
      x_rel = dx * math.cos(c.heading) + dy * math.sin(c.heading) - CAMERA_TO_FRONT - a.length / 2
      y_rel = -dx * math.sin(c.heading) + dy * math.cos(c.heading)
      if 0.5 < x_rel < RADAR_RANGE and abs(math.atan2(y_rel, x_rel + 1.0)) < RADAR_HALF_FOV:
        v_along = v * math.cos(p.heading - c.heading)
        points.append(structs.RadarData.RadarPoint(trackId=self.track_ids.setdefault(a.name, len(self.track_ids)),
                                                   dRel=x_rel, yRel=y_rel, vRel=v_along - c.plant.v))
    rr.points = points
    return rr

  def run(self) -> Result:
    try:
      return self._run()
    finally:
      for k, v in self.params_before.items():
        self.params.remove(k) if v is None else self.params.put(k, v)
      self.world.close()

  def _run(self) -> Result:
    sc = self.sc
    n = int(round(sc.duration / DT_CTRL))
    names = ("s", "d", "heading_err", "v", "a", "vEgo", "a_target", "accel_cmd", "enabled", "lat_active", "steer_cmd", "torque_out",
             "lat_accel", "curvature", "desired_curvature", "road_curvature", "saturated", "lead_present", "lead_radar", "lead_d",
             "model_lead_prob", "model_lead_x", "model_accel", "model_should_stop", "hard_brake_predicted", "lane_prob_left",
             "lane_prob_right", "lane_change_state", "should_stop", "long_state", "steer_limit_active", "gap", "controls_allowed",
             "lead_v", "lead_a", "model_lead_v", "model_lead_a", "a_mpc", "a_cruise", "steer_limit_accel", "steer_limit_binding")
    rec = {k: np.zeros(n) for k in names}
    actor_rec = {a.name: {k: np.full(n, np.nan) for k in ("gap", "clearance", "v", "started")} for a in sc.actors}
    sources: list[str] = []
    frames: dict[float, np.ndarray] = {}
    blocked_tx = can_invalid = 0
    sent: dict[int, int] = defaultdict(int)
    fcw_seen = False
    collided, collision_speed, collision_t, collision_side = None, 0.0, None, False

    radar_state: Any = log.RadarState.new_message()
    model = log.ModelDataV2.new_message()          # until the first frame has been through the model
    model_sp = custom.ModelDataV2SP.new_message()
    pending = None
    plan = log.LongitudinalPlan.new_message()
    actuators_output = None
    lat_delay = float(self.CP.steerActuatorDelay + 0.2)   # what lagd publishes until it has learned the car
    live_params = log.VehicleParameters.new_message(steerRatio=self.CP.steerRatio, stiffnessFactor=1.0, angleOffsetDeg=0.0, roll=0.0,
                                                    valid=True)
    plan_source = ""
    a_mpc = 0.0
    C = self.controls
    last_wall = time.monotonic()

    for i in range(n):
      self.t = t = i * DT_CTRL
      now_nanos = int(t * 1e9)

      # the person in the seat
      if sc.blinker is not None:
        self.car.driver.blinker = sc.blinker[2] if sc.blinker[0] <= t < sc.blinker[1] else 0
      self.car.driver_torque = sc.nudge[2] if sc.nudge is not None and sc.nudge[0] <= t < sc.nudge[1] else 0.0

      # car -> panda -> openpilot
      can = self.car.can_frames()
      self.safety.set_timer(int(t * 1e6))
      for f in can:
        self.safety.safety_rx_hook(libsafety_py.make_CANPacket(f.address, f.src, f.dat))
      if i % 100 == 0:
        self.safety.safety_tick()
      CS, _ = self.CI.update([(now_nanos, can)])
      if i > 50:
        can_invalid += not CS.canValid
      enabled = bool(CS.cruiseState.enabled)
      CS.vCruise = float(CS.cruiseState.speed * 3.6) if enabled else V_CRUISE_UNSET
      CS.vCruiseCluster = CS.vCruise

      # the physical world, whatever is perceived of it
      states = self._update_world(t)
      for a, gap, clearance, v_actor, closing in states:
        ar = actor_rec[a.name]
        ar["gap"][i], ar["clearance"][i], ar["v"][i], ar["started"][i] = gap, clearance, v_actor, a.t_start is not None
        if clearance < 0.0 and -(a.length + CAR_LENGTH) < gap <= 0.0 and collided is None and not (a.hidden_until_start and a.t_start is None):
          collided, collision_speed, collision_t, collision_side = a.name, max(closing, 0.0), t, gap < -0.5
      in_path = [gap for a, gap, clearance, _, _ in states if clearance < 0.0 and gap > 0.0]

      # 20 Hz: camera frame -> model -> radard -> planner. A frame takes one model period to become a plan
      if i % MODEL_DECIMATION == 0:
        if pending is not None:
          model, model_sp = pending[0].modelV2, pending[1].modelDataV2SP
          rr = self._radar(states)
          radar_sm = SimSM(i, now_nanos, carState=CS, modelV2=model)
          self.RD.update(cast(Any, radar_sm), rr)
          radar_state = cast(Any, self.RD.radar_state)
          long_active = enabled and not CS.gasPressed
          plan_sm = SimSM(i, now_nanos, radarState=radar_state, modelV2=model, carState=CS,
                          controlsState=log.ControlsState(longControlState=C.LoC.long_control_state, curvature=C.curvature),
                          selfdriveState=log.SelfdriveState(personality=sc.personality, enabled=enabled),
                          vehicleParameters=live_params, carControl=structs.CarControl(enabled=enabled, longActive=long_active),
                          carStateSP=custom.CarStateSP(), liveMapDataSP=custom.LiveMapDataSP(), gpsLocation=log.GpsLocationData(),
                          gpsLocationExternal=log.GpsLocationData(), modelDataV2SP=model_sp)
          self.planner.update(plan_sm)
          self.planner.publish(plan_sm, self.plan_pm)
          plan = self.plan_pm.last['longitudinalPlan'].longitudinalPlan
          plan_source = str(self.planner.mpc.source)
          a_mpc = get_accel_from_plan(self.planner.v_desired_trajectory, self.planner.a_desired_trajectory, CONTROL_N_T_IDX,
                                      action_t=self.CP.longitudinalActuatorDelay + DT_MDL)
          fcw_seen |= bool(self.planner.fcw)
        road, wide = self.world.render()
        if any(abs(t - k) < DT_MDL / 2 for k in self.keep_frames):
          frames[round(t, 2)] = road[::2, ::2].copy()
        pending = self.perception.update(road, wide, CS, C.lat_active, C.curvature, lat_delay, now_nanos)
        if i % 100 == 0:
          wall = time.monotonic()
          progress = f"  {sc.name}: t {t:5.1f} s {self.s_ego:6.1f} m  d {self.d_ego:+.2f} m  v {self.car.plant.v * 3.6:5.1f} km/h  "
          print(progress + f"a_target {float(plan.aTarget):+.2f}  ({wall - last_wall:.0f} s wall)", flush=True)
          last_wall = wall

      # 100 Hz: controlsd
      events = [log.OnroadEvent(overrideLongitudinal=True)] if (enabled and CS.gasPressed) else []
      C.sm = cast(Any, SimSM)(i, now_nanos, carState=CS, modelV2=model, longitudinalPlan=plan, radarState=radar_state,
                   selfdriveState=log.SelfdriveState(enabled=enabled, active=enabled, personality=sc.personality),
                   selfdriveStateSP=custom.SelfdriveStateSP(), vehicleParameters=live_params,
                   lateralTorqueParameters=self.torque_params, lateralDelay=log.LateralDelay(lateralDelay=lat_delay),
                   onroadEvents=events, driverMonitoringState=log.DriverMonitoringState(), driverAssistance=log.DriverAssistance(),
                   carOutput=car.CarOutput.new_message() if actuators_output is None else car.CarOutput.new_message(actuatorsOutput=actuators_output),
                   lateralManeuverPlan=log.LateralManeuverPlan())
      CC, lac_log = C.state_control()
      C.publish(CC, lac_log)
      C.get_params_sp(C.sm)
      CC_SP = C.state_control_ext(C.sm)
      CC.orientationNED = [0.0, 0.0, 0.0]

      # card: openpilot -> panda -> car. panda drops anything its safety model does not allow
      actuators_output, sendcan = self.CI.apply(CC.as_reader(), CC_SP, now_nanos)
      allowed = []
      for addr, dat, bus in sendcan:
        sent[addr] += 1
        if self.safety.safety_tx_hook(libsafety_py.make_CANPacket(addr, bus % 4, dat)):
          allowed.append(CanData(addr, dat, bus))
        else:
          blocked_tx += 1
      self.car.receive(allowed, now_nanos)

      c = self.car
      road_point = self.route.point(self.s_ego, sc.ego_lane, 0.0)
      rec["s"][i], rec["d"][i] = self.s_ego, self.d_ego
      rec["heading_err"][i] = (c.heading - road_point.heading + math.pi) % (2 * math.pi) - math.pi
      rec["v"][i], rec["a"][i], rec["vEgo"][i] = c.plant.v, c.plant.a, CS.vEgo
      rec["a_target"][i], rec["accel_cmd"][i] = float(plan.aTarget), CC.actuators.accel
      rec["enabled"][i], rec["lat_active"][i] = enabled, CC.latActive
      rec["steer_cmd"][i], rec["torque_out"][i] = c.steer_torque_cmd / STEER_MAX, CC.actuators.torque
      rec["lat_accel"][i], rec["curvature"][i] = c.lat_accel, c.curvature
      rec["desired_curvature"][i], rec["road_curvature"][i] = -C.desired_curvature, road_point.curvature   # left positive, like the plant
      rec["saturated"][i] = bool(lac_log.saturated) if hasattr(lac_log, "saturated") else False
      rec["lead_present"][i], rec["lead_radar"][i], rec["lead_d"][i] = radar_state.leadOne.present, radar_state.leadOne.radar, radar_state.leadOne.dRel
      rec["lead_v"][i], rec["lead_a"][i] = radar_state.leadOne.vLead, radar_state.leadOne.aLeadK
      rec["a_mpc"][i], rec["a_cruise"][i] = a_mpc, self.planner.a_cruise
      if len(model.leadsV3):
        rec["model_lead_prob"][i], rec["model_lead_x"][i] = model.leadsV3[0].prob, model.leadsV3[0].x[0]
        rec["model_lead_v"][i], rec["model_lead_a"][i] = model.leadsV3[0].v[0], model.leadsV3[0].a[0]
        rec["lane_prob_left"][i], rec["lane_prob_right"][i] = model.laneLineProbs[1], model.laneLineProbs[2]
      rec["model_accel"][i], rec["model_should_stop"][i] = model.action.desiredAcceleration, model.action.shouldStop
      rec["hard_brake_predicted"][i] = model.meta.hardBrakePredicted
      rec["lane_change_state"][i] = model.meta.laneChangeState.raw
      rec["should_stop"][i], rec["long_state"][i] = bool(plan.shouldStop), int(C.LoC.long_control_state)
      sl = self.planner.steer_limit_speed
      rec["steer_limit_active"][i], rec["steer_limit_accel"][i] = sl.active, sl.accel
      # it is what holds the car back when its number is the one the planner took
      rec["steer_limit_binding"][i] = sl.active and abs(sl.accel - float(plan.aTarget)) < 1e-3 and sl.accel < self.planner.a_cruise - 1e-3
      rec["gap"][i] = min(in_path) if in_path else np.nan
      rec["controls_allowed"][i] = self.safety.get_controls_allowed()
      sources.append(plan_source)

      self.car.step(0.0)

    return Result(scenario=sc.name, t=np.arange(n) * DT_CTRL, cols=rec, sources=sources, actors=actor_rec, collided=collided,
                  collision_speed=collision_speed, blocked_tx=blocked_tx, can_invalid=can_invalid,
                  disengagements=list(self.car.disengage_reasons), fcw=fcw_seen, frames=frames, sent=dict(sent),
                  collision_t=collision_t, collision_side=collision_side)


def run(scenario: Scenario, **kwargs) -> Result:
  return ClosedLoop(scenario, **kwargs).run()
