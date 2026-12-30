import unittest

import numpy as np

from openpilot.common.prefix import OpenpilotPrefix
from openpilot.sunnypilot.tools.altis_sim.closed_loop import ClosedLoop, Config
from openpilot.sunnypilot.tools.altis_sim.metrics import evaluate
from openpilot.sunnypilot.tools.altis_sim.plant import LongPlant, PlantParams
from openpilot.sunnypilot.tools.altis_sim.scenarios import all_scenarios


def run(name, cfg=None, plant=None):
  sc = next(s for s in all_scenarios() if s.name == name)
  with OpenpilotPrefix():
    return evaluate(ClosedLoop(sc, cfg or Config(), plant).run())


class TestPlant(unittest.TestCase):
  def test_follows_a_step_with_the_identified_lag(self):
    plant = LongPlant(v0=15.0)
    a = [plant.step(1.0)[1] for _ in range(300)]
    t63 = next(i for i, x in enumerate(a) if x > 0.63) * 0.01
    self.assertGreater(t63, 0.15)
    self.assertLess(t63, 0.6)
    self.assertAlmostEqual(a[-1], 1.0, delta=0.05)

  def test_rejects_a_grade(self):
    plant = LongPlant(v0=15.0)
    a = [plant.step(0.0, grade_accel=0.6)[1] for _ in range(600)]
    self.assertLess(min(a), -0.2)                # the hill is felt at first
    self.assertAlmostEqual(a[-1], 0.0, delta=0.05)  # and the PCM takes it out

  def test_stays_stopped_until_asked_to_go(self):
    plant = LongPlant(v0=0.0)
    for _ in range(200):
      plant.step(-0.5)
    self.assertEqual(plant.v, 0.0)
    moved_after = next(i for i in range(300) if plant.step(0.5)[0] > 0.0) * 0.01
    self.assertAlmostEqual(moved_after, PlantParams().launch_delay + PlantParams().delay, delta=0.05)

  def test_cannot_brake_without_permit_braking(self):
    plant = LongPlant(v0=20.0)
    a = [plant.step(-2.0, permit_braking=False)[1] for _ in range(300)]
    self.assertGreater(min(a), -0.6)


class TestClosedLoop(unittest.TestCase):
  def test_stops_behind_a_stopping_lead_and_follows_it_away(self):
    m = run("lead stops at a light then goes")
    self.assertFalse(m["collision"])
    self.assertGreater(m["stop_gap"], 2.5)
    self.assertLess(m["stop_gap"], 7.0)
    self.assertLess(m["launch_delay"], 4.0)
    self.assertLess(m["jerk_max"], 3.0)

  def test_holds_set_speed_over_a_hill(self):
    m = run("cruise 70 km/h over a 6 % hill and descent")
    self.assertLess(m["cruise_err_rms"], 0.5)

  def test_light_standstill_hold_launches_sooner_and_stops_the_same(self):
    stock = run("stop and go, 0-30 km/h waves")
    light = run("stop and go, 0-30 km/h waves", Config("light_hold", light_hold=True))
    self.assertLess(light["launch_delay"], stock["launch_delay"] - 0.25)
    self.assertFalse(light["collision"])
    self.assertAlmostEqual(light["stop_gap_min"], stock["stop_gap_min"], delta=0.3)
    self.assertAlmostEqual(light["jerk_rms"], stock["jerk_rms"], delta=0.05)

  def test_light_standstill_hold_is_not_used_on_a_hill(self):
    stock = run("stop and go on a 7 % uphill")
    light = run("stop and go on a 7 % uphill", Config("light_hold", light_hold=True))
    self.assertAlmostEqual(light["launch_delay"], stock["launch_delay"], delta=0.02)

  def test_real_traces_load(self):
    real = [s for s in all_scenarios() if "real" in s.tags]
    self.assertEqual(len(real), 46)
    for s in real:
      lead_v = s.lead_v
      assert lead_v is not None
      self.assertTrue(np.all(np.isfinite(lead_v)) and np.all(lead_v >= 0.0))
      self.assertLess(np.abs(s.grade).max(), 1.01)


if __name__ == "__main__":
  unittest.main()
