"""
Curve simulation: does the car arrive at each bend at a speed its steering can hold?

The road is a curvature profile along distance, synthetic or recorded from real drives. The planner
sees it through a model message built from the true geometry (perfect perception, constant-speed
plan), then the same longitudinal loop as long_sim.py drives the plant. There is no lateral
dynamics model: the measured torque limit of the EPS is compared with the lateral acceleration
the road demands at the simulated speed.
"""
import json
import os
from dataclasses import dataclass, field

import numpy as np

from openpilot.common.constants import CV
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.tools.corolla_sim.long_sim import DATA, LongSim, Scenario, make_model, smooth
from openpilot.tools.corolla_sim.plant import steer_capability

DS = 2.0
MIN_SPEED = 3.0  # m/s, slower than this is not scored (the measured steering limit starts at 5 m/s and is held flat below)
T_IDXS = np.array(ModelConstants.T_IDXS)


@dataclass
class CurveScenario(Scenario):
  kappa: np.ndarray = field(default_factory=lambda: np.zeros(0))  # 1/m every DS meters
  v_real: np.ndarray | None = None     # m/s every DS meters, the recorded drive (None for synthetic roads)


def _scenario(name, tag, group, kappa, v0, v_cruise, v_real=None, meta=None):
  length = (len(kappa) - 1) * DS
  n = round(length / 3.0 / DT_MDL)  # enough time to drive it at 3 m/s
  z = np.zeros(n)
  return CurveScenario(name, tag, v0, np.full(n, v_cruise), z.astype(bool), z, z, z, z, group=group, meta=meta or {}, kappa=kappa, v_real=v_real)


def synthetic_curve(name, v_kph, radius, straight=250., arc_deg=90., transition=40.):
  """Straight, clothoid in, constant radius arc, clothoid out, straight."""
  arc = np.deg2rad(arc_deg) * radius
  bp = np.cumsum([0, straight, transition, arc, transition, straight])
  s = np.arange(0, bp[-1], DS)
  kappa = np.interp(s, bp, [0, 0, 1 / radius, 1 / radius, 0, 0])
  return _scenario(name, "synthetic", "synthetic", kappa, v_kph * CV.KPH_TO_MS, v_kph * CV.KPH_TO_MS)


def synthetic_curve_scenarios() -> list[CurveScenario]:
  return [
    synthetic_curve("freeway bend R600 at 100", 100, 600),
    synthetic_curve("freeway ramp R150 at 90", 90, 150, arc_deg=120),
    synthetic_curve("interchange loop R60 at 80", 80, 60, arc_deg=270, transition=50),
    synthetic_curve("provincial road R120 at 70", 70, 120),
    synthetic_curve("mountain road R40 at 60", 60, 40, arc_deg=100, transition=25),
    synthetic_curve("mountain hairpin R18 at 50", 50, 18, arc_deg=170, transition=15),
    synthetic_curve("city sweep R80 at 50", 50, 80),
    synthetic_curve("gentle curve R400 at 80", 80, 400),
  ]


def real_curve_scenarios(limit=None) -> list[CurveScenario]:
  arr = np.load(os.path.join(DATA, "real_curves.npy")).astype(np.float64)
  with open(os.path.join(DATA, "real_curves.json")) as f:
    index = json.load(f)
  out = []
  for m in index:
    a = arr[m["id"], :m["n"]]
    kappa, v_real = a[:, 0] / 1000., a[:, 1]
    # set speed: what the recorded driver held on the open parts of this road
    out.append(_scenario(f"real curve #{m['id']} ({m['group']})", "real", m["group"], kappa, float(v_real[0]), float(np.percentile(v_real, 90)), v_real, m))
    if limit and len(out) >= limit:
      break
  return out


class CurveSim(LongSim):
  sc: CurveScenario

  def _kappa(self, s):
    return np.interp(s, np.arange(len(self.sc.kappa)) * DS, self.sc.kappa)

  def _model(self, i, v_ego):
    sc, x = self.sc, self.plant.x
    if x >= (len(sc.kappa) - 1) * DS - 1.0:
      self.done = True
    v = max(v_ego, 0.5)
    yaw_rates = v * self._kappa(x + v * T_IDXS)
    # worst case for the curve logic: a model that wants to hold the set speed and does not slow for bends by itself
    desired_accel = float(np.clip(0.5 * (sc.v_cruise[i] - v_ego), -1.0, 1.5))
    return make_model(v_ego, desired_accel, yaw_rates=yaw_rates)

  def _curvature(self) -> float:
    return float(self._kappa(self.plant.x))


def metrics(sc: CurveScenario, o: dict) -> dict:
  v, a, x = o["v"], o["a"], o["x"]
  kappa = np.interp(x, np.arange(len(sc.kappa)) * DS, sc.kappa)
  demand = v ** 2 * np.abs(kappa)
  capability = np.array([steer_capability(vi) for vi in v])
  moving = v > MIN_SPEED
  over = (demand > capability) & moving
  jerk = np.gradient(smooth(a, 5), DT_MDL)
  m = {
    "over_limit_s": float(over.sum() * DT_MDL),                     # time the road asks for more than the EPS can give
    "shortfall_max": float(np.max(np.where(moving, demand - capability, -9.0))),
    "lat_accel_max": float(demand.max()),
    "decel_max": float(-a.min()),
    "jerk_rms": float(np.sqrt(np.mean(jerk ** 2))),
    "jerk_max": float(np.abs(jerk).max()),
    "dist": float(x[-1]),
    "time": float(len(v) * DT_MDL),
  }
  if sc.v_real is not None:
    s = np.arange(len(sc.v_real)) * DS
    keep = s <= x[-1]
    m["time_real"] = float(np.sum(DS / np.maximum(sc.v_real[keep], 1.0)))
    demand_real = sc.v_real[keep] ** 2 * np.abs(sc.kappa[keep])
    m["lat_accel_max_real"] = float(demand_real.max())
  else:
    m["time_real"] = m["time"]
  return m
