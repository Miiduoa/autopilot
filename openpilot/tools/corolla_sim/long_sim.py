"""
Closed-loop longitudinal simulation for the gasoline Corolla / Corolla Altis TSS2.

The real code runs in the loop: LongitudinalPlanner (20 Hz) -> LongControl (100 Hz) -> Toyota
CarController (100 Hz, the PCM compensation and PERMIT_BRAKING logic) -> identified plant.
Lead vehicles come from scenarios: synthetic ones, or replays of leads seen by the radar of real cars.
"""
import json
import os
from dataclasses import dataclass, field

import numpy as np

from opendbc.car import ACCELERATION_DUE_TO_GRAVITY, structs
from opendbc.car.structs import car
from opendbc.car.common.simple_kalman import KF1D, get_kalman_gain
from opendbc.car.toyota.carcontroller import CarController
from opendbc.car.toyota.interface import CarInterface
from opendbc.car.toyota.values import CAR, DBC
from openpilot.cereal import custom, log
from openpilot.common.constants import CV
from openpilot.common.realtime import DT_CTRL, DT_MDL
from openpilot.selfdrive.controls.lib.longcontrol import LongControl
from openpilot.selfdrive.controls.lib.longitudinal_planner import LongitudinalPlanner
from openpilot.selfdrive.controls.radard import KalmanParams, Track
from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.tools.corolla_sim.plant import GasCorollaPlant, PlantParams

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
STEPS = round(DT_MDL / DT_CTRL)
CRASH_GAP = 0.4


@dataclass
class Scenario:
  name: str
  tag: str
  v0: float
  v_cruise: np.ndarray            # m/s, 20 Hz
  lead_present: np.ndarray        # 20 Hz
  d_ref: np.ndarray               # m, gap to the lead as seen by the reference (recorded) ego
  v_lead: np.ndarray              # m/s, absolute
  lead_id: np.ndarray
  grade: np.ndarray               # g*sin(pitch), + uphill
  group: str = "synthetic"
  meta: dict = field(default_factory=dict)
  v_ref: np.ndarray | None = None  # speed of the recorded ego, for replays

  @property
  def n(self):
    return len(self.v_lead)


def synthetic(name, tag, duration, v0, d0, bp, v_lead, v_cruise=None, grade_bp=None, grade_v=None, lead=True):
  n = round(duration / DT_MDL)
  t = np.arange(n) * DT_MDL
  vl = np.interp(t, bp, v_lead)
  gr = np.interp(t, grade_bp, grade_v) if grade_bp is not None and grade_v is not None else np.zeros(n)
  vc = v_cruise if v_cruise is not None else max(*v_lead, v0) + 3.
  return Scenario(name, tag, v0, np.full(n, vc), np.full(n, lead), np.full(n, float(d0)), vl, np.zeros(n), gr)


def synthetic_scenarios() -> list[Scenario]:
  kph = CV.KPH_TO_MS
  s = [
    synthetic("cruise up to 100 from 60, no lead", "cruise", 40, 60 * kph, 200, [0, 40], [0, 0], v_cruise=100 * kph, lead=False),
    synthetic("cruise 110 over rolling hills, no lead", "cruise", 60, 110 * kph, 200, [0, 60], [0, 0], v_cruise=110 * kph, lead=False,
              grade_bp=[0, 10, 20, 30, 40, 50, 60], grade_v=[0, 0.5, -0.5, 0.6, -0.6, 0.3, 0]),
    synthetic("launch from stop to 50, no lead", "cruise", 30, 0, 200, [0, 30], [0, 0], v_cruise=50 * kph, lead=False),
    synthetic("follow steady lead at 100", "follow", 40, 100 * kph, 45, [0, 40], [100 * kph] * 2),
    synthetic("lead 90 brakes at 1 m/s2 to 50", "lead_brake", 40, 90 * kph, 40, [0, 8, 8 + 40 * kph / 1.0, 40], [90 * kph, 90 * kph, 50 * kph, 50 * kph]),
    synthetic("lead 90 brakes at 3 m/s2 to 30", "lead_brake", 35, 90 * kph, 40, [0, 8, 8 + 60 * kph / 3.0, 35], [90 * kph, 90 * kph, 30 * kph, 30 * kph]),
    synthetic("lead 60 emergency stop 5 m/s2", "lead_brake", 30, 60 * kph, 28, [0, 6, 6 + 60 * kph / 5.0, 30], [60 * kph, 60 * kph, 0, 0]),
    synthetic("lead 110 emergency stop 6 m/s2", "lead_brake", 35, 110 * kph, 48, [0, 6, 6 + 110 * kph / 6.0, 35], [110 * kph, 110 * kph, 0, 0]),
    synthetic("approach stopped car from 80", "approach", 40, 80 * kph, 180, [0, 40], [0, 0], v_cruise=80 * kph),
    synthetic("approach stopped car from 50", "approach", 35, 50 * kph, 110, [0, 35], [0, 0], v_cruise=50 * kph),
    synthetic("approach slow lead 40 at 100", "approach", 45, 100 * kph, 150, [0, 45], [40 * kph] * 2, v_cruise=100 * kph),
    synthetic("city stop and go waves", "stop_and_go", 90, 0, 6,
              [0, 3, 9, 18, 24, 30, 34, 40, 48, 54, 60, 66, 74, 80, 90], [0, 0, 8, 8, 0, 0, 5, 5, 0, 0, 10, 10, 0, 0, 0], v_cruise=50 * kph),
    synthetic("traffic jam creep", "stop_and_go", 80, 0, 5,
              [0, 2, 6, 10, 14, 20, 24, 30, 34, 40, 46, 52, 56, 62, 70, 80], [0, 0, 3, 3, 0, 0, 2, 2, 0, 0, 4, 4, 0, 0, 3, 3], v_cruise=50 * kph),
    synthetic("lead launches from light to 60", "stop_and_go", 35, 0, 5, [0, 3, 3 + 60 * kph / 2.0, 35], [0, 0, 60 * kph, 60 * kph], v_cruise=70 * kph),
    synthetic("highway speed oscillation 80-100", "follow", 80, 90 * kph, 40,
              [0, 10, 20, 30, 40, 50, 60, 70, 80], [90 * kph, 100 * kph, 80 * kph, 100 * kph, 80 * kph, 100 * kph, 80 * kph, 90 * kph, 90 * kph]),
    synthetic("follow uphill then downhill at 70", "follow", 60, 70 * kph, 35, [0, 60], [70 * kph] * 2,
              grade_bp=[0, 8, 14, 28, 34, 48, 54, 60], grade_v=[0, 0, 0.7, 0.7, -0.7, -0.7, 0, 0]),
  ]
  # cut-in: a slower car pulls in close ahead
  for v_ego, v_cut, gap in ((100, 85, 18), (60, 45, 10), (110, 100, 14)):
    c = synthetic(f"cut-in at {gap} m, ego {v_ego} lead {v_cut}", "cutin", 35, v_ego * kph, 120, [0, 35], [v_ego * kph] * 2, v_cruise=v_ego * kph)
    k = round(8 / DT_MDL)
    c.v_lead[k:] = v_cut * kph
    c.d_ref[k:] = gap
    c.lead_id[k:] = 1
    s.append(c)
  return s


def real_lead_scenarios(groups=("gas18", "tw"), tags=None, limit=None) -> list[Scenario]:
  """Leads recorded by the radar of real Corollas (10 Hz, see README.md)."""
  arr = np.load(os.path.join(DATA, "real_leads.npy")).astype(np.float64)
  with open(os.path.join(DATA, "real_leads.json")) as f:
    index = json.load(f)
  out = []
  for m in index:
    if m["group"] not in groups or (tags and m["tag"] not in tags):
      continue
    a = arr[m["id"], :m["n"]]
    t10 = np.arange(len(a)) * 0.1
    t = np.arange(round(t10[-1] / DT_MDL)) * DT_MDL
    k = np.minimum((t / 0.1 + 1e-6).astype(int), len(a) - 1)
    present = a[k, 0] > 0.5
    v_ego_real = np.interp(t, t10, a[:, 3])
    # the recorded driver slowed for things this replay cannot see (lights, turns): never cruise much faster than they did
    w = round(5.0 / DT_MDL)
    v_cruise = np.array([v_ego_real[max(i - w, 0):i + w].max() for i in range(len(t))]) + 2.0
    out.append(Scenario(f"real #{m['id']} ({m['group']})", m["tag"], float(v_ego_real[0]), np.maximum(v_cruise, 5.0), present, a[k, 1], a[k, 2], a[k, 5],
                        np.interp(t, t10, a[:, 4]), group=m["group"], meta=dict(m), v_ref=v_ego_real))
    if limit and len(out) >= limit:
      break
  return out


def make_model(v_ego: float, desired_accel: float, yaw_rates=None, speeds=None):
  """A modelV2 message for a known path: straight unless yaw rates along the plan are given."""
  t = np.array(ModelConstants.T_IDXS)
  speeds = np.full(len(t), max(v_ego, 0.0)) if speeds is None else np.asarray(speeds)
  model = log.ModelDataV2()
  for model_lead in model.init('leadsV3', len(ModelConstants.LEAD_T_OFFSETS)):
    model_lead.prob = 0.0
  model.position.t = model.velocity.t = model.orientationRate.t = t.tolist()
  model.position.x = np.concatenate([[0.0], np.cumsum(0.5 * (speeds[1:] + speeds[:-1]) * np.diff(t))]).tolist()
  model.velocity.x = speeds.tolist()
  model.orientationRate.z = (np.zeros(len(t)) if yaw_rates is None else np.asarray(yaw_rates)).tolist()
  model.action.desiredAcceleration = desired_accel
  return model


class FakeCarState:
  """The bits of Toyota's CarState the CarController reads."""
  def __init__(self):
    self.out = structs.CarState()
    self.gvc = 0.0
    self.pcm_acc_status = 8
    self.acc_type = 1
    self.pcm_follow_distance = 2
    self.lkas_hud = {}
    self.secoc_synchronization = None


def get_car_params(cp_patch=None):
  CP = CarInterface.get_non_essential_params(CAR.TOYOTA_COROLLA_TSS2)
  CP_SP = CarInterface.get_non_essential_params_sp(CP, CAR.TOYOTA_COROLLA_TSS2)
  if cp_patch is not None:
    cp_patch(CP, CP_SP)
  return CP, CP_SP


class LongSim:
  def __init__(self, sc: Scenario, personality=log.LongitudinalPersonality.standard, plant_params: PlantParams | None = None,
               cp_patch=None, seed=0):
    self.sc = sc
    self.personality = personality
    self.CP, self.CP_SP = get_car_params(cp_patch)
    self.planner = LongitudinalPlanner(self.CP, self.CP_SP, init_v=sc.v0)
    self.LoC = LongControl(self.CP, self.CP_SP)
    self.CC = CarController(DBC[CAR.TOYOTA_COROLLA_TSS2], self.CP, self.CP_SP)
    self.plant = GasCorollaPlant(sc.v0, 0.0, plant_params)
    self.CS = FakeCarState()
    self.cc_sp = structs.CarControlSP()
    self.rng = np.random.default_rng(seed)

    Q = [[0.0, 0.0], [0.0, 100.0]]
    A = [[1.0, DT_CTRL], [0.0, 1.0]]
    K = get_kalman_gain(DT_CTRL, np.array(A), np.array([[1.0, 0.0]]), np.array(Q), 0.3)
    self.kf = KF1D(x0=[[sc.v0], [0.0]], A=A, C=[1.0, 0.0], K=K)
    self.track = None
    self.track_id = None
    self.x_lead = 0.0
    self.done = False

  def _lead_msg(self, i, x_ego, v_ego_true):
    """Leads live in the simulated world: a car keeps its own speed, and is placed relative to the
    simulated ego when it first shows up or cuts in, or relative to the car it was hidden behind."""
    sc = self.sc
    lead = log.RadarState.LeadData()
    if not sc.lead_present[i]:
      self.track = None
      return lead, None

    lid, d, v_lead = int(sc.lead_id[i]), float(sc.d_ref[i]), float(sc.v_lead[i])
    had_lead = self.track is not None and i > 0 and sc.lead_present[i - 1]
    same_car = had_lead and (lid == self.track_id or (abs(d - sc.d_ref[i - 1]) < 3.0 and abs(v_lead - sc.v_lead[i - 1]) < 1.5))
    if same_car:
      self.x_lead += v_lead * DT_MDL
    elif had_lead and d > sc.d_ref[i - 1]:
      self.x_lead += d - sc.d_ref[i - 1]      # the old lead left, this one was ahead of it
    else:
      # new car ahead, or a cut-in. the recording only tells us how that looked from the recorded ego, so the
      # replay ends here if the simulated ego arrives much faster than the recorded one did
      if sc.v_ref is not None and v_ego_true > sc.v_ref[i] + 2.0:
        self.done = True
        return lead, None
      self.x_lead = x_ego + d
    if not same_car or (lid != self.track_id and self.track is None):
      self.track = Track(lid, v_lead, KalmanParams(DT_MDL))
    self.track_id = lid
    gap = self.x_lead - x_ego
    self.track.update(max(gap, 0.0), 0.0, v_lead - v_ego_true, v_lead)
    return log.RadarState.LeadData(**self.track.get_RadarState(0.0)), gap

  def _model(self, i, v_ego):
    # no vision model in this sim: its acceleration request never binds, only the lead policy and cruise do
    return make_model(v_ego, float(self.planner.output_a_target + 0.5))

  def _curvature(self) -> float:
    return 0.0

  def run(self):
    sc, plant, CS = self.sc, self.plant, self.CS
    n = sc.n
    out = {k: np.zeros(n) for k in ("t", "x", "v", "a", "gap", "v_lead", "a_target", "accel_cmd", "lead", "should_stop")}
    a_target, should_stop = 0.0, sc.v0 < 0.3
    v_ego, a_ego = sc.v0, 0.0
    for i in range(n):
      lead, gap = self._lead_msg(i, plant.x, plant.v)
      if self.done:
        return {k: v[:i] for k, v in out.items()}
      radar = log.RadarState(leadOne=lead, leadTwo=lead)
      model = self._model(i, v_ego)
      if self.done:
        return {k: v[:i] for k, v in out.items()}
      sm = {
        'radarState': radar,
        'modelV2': model,
        'carState': car.CarState(vEgo=v_ego, aEgo=a_ego, standstill=plant.v <= 0.0, vCruise=float(sc.v_cruise[i] * CV.MS_TO_KPH),
                                 vCruiseCluster=float(sc.v_cruise[i] * CV.MS_TO_KPH)),
        'controlsState': log.ControlsState(longControlState=self.LoC.long_control_state, curvature=self._curvature()),
        'selfdriveState': log.SelfdriveState(personality=self.personality),
        'vehicleParameters': log.VehicleParameters(),
        'carControl': car.CarControl(enabled=True),
        'carStateSP': custom.CarStateSP(),
        'liveMapDataSP': custom.LiveMapDataSP(),
        'gpsLocation': log.GpsLocationData(),
      }
      self.planner.update(sm)
      a_target, should_stop = float(self.planner.output_a_target), bool(self.planner.output_should_stop)

      out["t"][i] = i * DT_MDL
      out["x"][i], out["v"][i], out["a"][i] = plant.x, plant.v, plant.a
      out["gap"][i] = gap if gap is not None else np.nan
      out["v_lead"][i] = sc.v_lead[i] if gap is not None else np.nan
      out["lead"][i] = gap is not None
      out["a_target"][i], out["should_stop"][i] = a_target, should_stop

      grade = float(sc.grade[i])
      pitch = float(np.arcsin(np.clip(grade / ACCELERATION_DUE_TO_GRAVITY, -0.5, 0.5)))
      for _ in range(STEPS):
        cs = CS.out
        cs.vEgo, cs.aEgo, cs.vEgoRaw = v_ego, a_ego, plant.v
        cs.standstill = plant.v <= 0.0
        cs.cruiseState.enabled = True
        cs.cruiseState.standstill = False
        CS.gvc = plant.a
        accel = float(self.LoC.update(True, cs, a_target, should_stop, (self.CC.params.ACCEL_MIN, self.CC.params.ACCEL_MAX)))

        cc = structs.CarControl()
        cc.enabled = cc.longActive = True
        cc.latActive = False
        cc.actuators.accel = accel
        cc.actuators.longControlState = self.LoC.long_control_state
        cc.orientationNED = [0.0, pitch, 0.0]
        cc.hudControl.leadVisible = gap is not None
        self.CC.update(cc.as_reader(), self.cc_sp, CS, 0)
        plant.step(self.CC.accel, self.CC.permit_braking, grade)
        kx = self.kf.update(plant.v)
        v_ego, a_ego = float(kx[0]), float(kx[1])
      out["accel_cmd"][i] = self.CC.accel
    return out


def smooth(x, k):
  return np.convolve(np.pad(x, k // 2, mode="edge"), np.ones(k) / k, "valid")[:len(x)]


def metrics(sc: Scenario, o: dict) -> dict | None:
  # Detect threshold crossings before filtering incomplete replays. The plant has no
  # collision dynamics, so post-contact motion and negative TTC are meaningless.
  contacts = np.flatnonzero((o["lead"] > 0.5) & (o["gap"] < CRASH_GAP))
  if len(contacts):
    o = {k: samples[:contacts[0] + 1] for k, samples in o.items()}
  elif len(o["t"]) < 200:
    return None
  lead = o["lead"] > 0.5
  v, a, gap = o["v"], o["a"], np.maximum(o["gap"], 0.)
  jerk = np.gradient(smooth(a, 5), DT_MDL) if len(a) > 1 else np.zeros_like(a)  # 0.25 s smoothing
  moving = v > 0.5
  closing = np.where(lead, v - o["v_lead"], 0.0)
  ttc = np.where(lead & (closing > 0.5), gap / np.maximum(closing, 0.5), 99.0)
  if len(contacts):
    ttc[-1] = 0.
  settle = np.arange(len(v)) * DT_MDL > 3.0                 # replays start wherever the human was
  follow = lead & (v > 8.0) & settle
  hw = gap[follow] / v[follow]
  # A sample at t=0 begins an interval. The final sample has no interval after it.
  def seconds(condition):
    return float(np.count_nonzero(condition[:-1]) * DT_MDL)

  m = {
    "crash": bool(len(contacts)),
    "min_gap": float(np.nanmin(gap[lead])) if lead.any() else np.nan,
    "min_ttc": 0. if len(contacts) else float(ttc[settle].min()),
    "danger_s": seconds((ttc < 2.0) & settle),
    "tailgate_s": seconds(lead & settle & (v > 8.0) & (gap / np.maximum(v, 1.0) < 0.8)),
    "headway": float(np.nanmedian(hw)) if len(hw) else np.nan,
    "jerk_rms": float(np.sqrt(np.mean(jerk[moving] ** 2))) if moving.any() else 0.0,
    "jerk_max": float(np.abs(jerk).max()),
    "harsh_s": seconds(np.abs(jerk) > 2.5),
    "accel_rms": float(np.sqrt(np.mean(a[moving] ** 2))) if moving.any() else 0.0,
    "decel_max": float(-a.min()),
    "brake_s": seconds(a < -0.6),
    "dist": float(o["x"][-1]),
    "duration": float(o["t"][-1]),
    "v_mean": float(v.mean()),
  }
  # launch delay: lead pulls away from a stop, how long until we move
  delays = []
  stopped = (v < 0.05) & lead
  for k in np.flatnonzero(stopped[:-1] & (o["v_lead"][:-1] < 0.3) & (o["v_lead"][1:] >= 0.3)):
    go = np.flatnonzero(v[k:] > 0.5)
    if len(go):
      delays.append(go[0] * DT_MDL)
  m["launch_delay"] = float(np.mean(delays)) if delays else np.nan
  if sc.v_ref is not None:
    m["dist_real"] = float(np.sum(sc.v_ref[:len(v)-1]) * DT_MDL)
  stop_gaps = gap[stopped & (o["v_lead"] < 0.1)]
  m["stop_gap"] = float(np.median(stop_gaps)) if len(stop_gaps) else np.nan
  # speed error against the set speed when nothing is ahead
  free = ~lead & settle
  m["cruise_err"] = float(np.sqrt(np.mean((v[free] - sc.v_cruise[:len(v)][free]) ** 2))) if free.sum() > 200 and sc.tag == "cruise" else np.nan
  return m
