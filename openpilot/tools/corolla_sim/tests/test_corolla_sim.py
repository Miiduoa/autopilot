import warnings

import numpy as np

from openpilot.common.test import OpenpilotTestCase
from openpilot.tools.corolla_sim import curve_sim, long_sim, variants
from openpilot.tools.corolla_sim.plant import DT, GasCorollaPlant, steer_capability


def run_long(name: str, variant: str = "current") -> dict:
  sc = next(s for s in long_sim.synthetic_scenarios() if s.name == name)
  with variants.apply(variant) as cp_patch:
    m = long_sim.metrics(sc, long_sim.LongSim(sc, cp_patch=cp_patch).run())
  assert m is not None
  return m


def run_curve(name: str, variant: str = "current") -> dict:
  sc = next(s for s in curve_sim.synthetic_curve_scenarios() if s.name == name)
  with variants.apply(variant) as cp_patch:
    return curve_sim.metrics(sc, curve_sim.CurveSim(sc, cp_patch=cp_patch).run())


class TestPlant(OpenpilotTestCase):
  def test_brakes(self):
    plant = GasCorollaPlant(20.0, 0.0)
    for _ in range(round(2.0 / DT)):
      plant.step(-2.0, True, 0.0)
    assert -2.3 < plant.a < -2.0  # a little more than asked for

  def test_gas_is_slower_than_brakes(self):
    gas, brake = GasCorollaPlant(20.0, 0.0), GasCorollaPlant(20.0, 0.0)
    for _ in range(round(0.4 / DT)):
      gas.step(0.6, False, 0.0)
      brake.step(-0.6, True, 0.0)
    assert 0 < gas.a < -brake.a

  def test_launch_takes_time(self):
    plant = GasCorollaPlant(0.0, 0.0)
    t = 0.0
    while plant.v < 0.5 and t < 5.0:
      plant.step(1.0, False, 0.0)
      t += DT
    assert 0.8 < t < 2.0

  def test_steer_capability(self):
    assert 1.7 < steer_capability(10.0) < 2.0 < steer_capability(30.0)


class TestLongSim(OpenpilotTestCase):
  def setup_method(self):
    warnings.simplefilter("ignore")

  def test_follows_at_a_safe_distance(self):
    m = run_long("follow steady lead at 100")
    assert not m["crash"]
    assert 1.5 < m["headway"] < 2.2
    assert m["danger_s"] == 0 and m["harsh_s"] == 0

  def test_stops_behind_a_stopped_car(self):
    m = run_long("approach stopped car from 50")
    assert not m["crash"]
    assert 4.0 < m["stop_gap"] < 10.0
    assert m["decel_max"] < 2.5

  def test_curve_limit_leaves_straight_roads_alone(self):
    # Light Standstill Hold is the other thing this fork changes on a straight road, so it is left out of both sides
    for name in ("lead 90 brakes at 3 m/s2 to 30", "lead launches from light to 60"):
      current, baseline = run_long(name, "current_no_light_hold"), run_long(name, "baseline")
      assert current == baseline or all(np.isclose(current[k], baseline[k], equal_nan=True) for k in current)

  def test_light_standstill_hold_only_changes_the_launch(self):
    name = "lead launches from light to 60"
    current, without = run_long(name), run_long(name, "current_no_light_hold")
    assert not current["crash"] and not without["crash"]
    assert without["launch_delay"] - 0.6 < current["launch_delay"] < without["launch_delay"], "pulls away sooner, by less than the unwinding it saves"
    assert current["danger_s"] == 0 and current["min_ttc"] > 3.0

    # a scenario without a stop is the same drive
    name = "lead 90 brakes at 3 m/s2 to 30"
    current, without = run_long(name), run_long(name, "current_no_light_hold")
    assert current == without or all(np.isclose(current[k], without[k], equal_nan=True) for k in current)

  def test_real_leads_load(self):
    scs = long_sim.real_lead_scenarios(limit=5)
    assert len(scs) == 5
    assert all(sc.lead_present.any() and np.isfinite(sc.v_cruise).all() for sc in scs)


class TestCurveSim(OpenpilotTestCase):
  def setup_method(self):
    warnings.simplefilter("ignore")

  def test_steering_can_hold_the_curve(self):
    for name in ("mountain road R40 at 60", "freeway ramp R150 at 90"):
      m = run_curve(name)
      assert m["over_limit_s"] == 0
      assert m["shortfall_max"] > -0.4, "slowed down more than the steering needs"
      assert m["decel_max"] < 1.5 and m["jerk_max"] < 2.5

  def test_upstream_runs_wide(self):
    # what the limit is for: without it this road asks for several times what the EPS can give
    m = run_curve("mountain road R40 at 60", "baseline")
    assert m["over_limit_s"] > 3.0 and m["shortfall_max"] > 2.0

  def test_gentle_curves_cost_nothing(self):
    for name in ("freeway bend R600 at 100", "gentle curve R400 at 80"):
      assert abs(run_curve(name)["time"] - run_curve(name, "baseline")["time"]) < 0.2

  def test_real_curves_load(self):
    scs = curve_sim.real_curve_scenarios(limit=5)
    assert len(scs) == 5
    assert all(np.abs(sc.kappa).max() > 1e-3 for sc in scs)
