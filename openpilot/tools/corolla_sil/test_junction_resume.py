"""No hindsight from a physical line or scoring label in the continuation of an observed red."""
from itertools import product
import unittest
from unittest.mock import Mock

from openpilot.tools.corolla_sil import junction_resume as jr
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


class TestLightHistory(unittest.TestCase):
  def make_loop(self, lights):
    obj = object.__new__(jr.ContinueRed)
    obj.obs = jr.junction.Inputs("right", "right", lights, (0, 0), jr.OBSERVED)
    obj.car = Mock()
    obj.car.plant.x = jr.OBSERVED
    obj.evidence = jr.junction.Evidence("pace")
    obj.extra = []
    obj.release = None
    return obj

  def test_green_requires_half_a_second_and_unknown_resets_it(self):
    obj = self.make_loop(((0., "red"), (5., "green"), (5.4, "unknown"), (5.5, "green")))
    obj.evidence.signal.update(4.95, "red")
    for tick in range(100, 120):
      self.assertTrue(obj._forecast(tick/20., 0., 0., False)[1])
      self.assertIsNone(obj.release)
    self.assertFalse(obj._forecast(6., 0., 0., False)[1])
    self.assertEqual(obj.release, 6.)
    self.assertEqual(len(obj.extra), 20)

  def test_no_new_signal_latch_after_line(self):
    obj = self.make_loop(((0., "green"), (5., "red")))
    obj.evidence.signal.update(4.95, "green")
    self.assertFalse(obj._forecast(5., 0., 0., False)[1])
    self.assertEqual(obj.extra, [])
    self.assertFalse(obj.evidence.signal.red)

  def test_before_line_uses_original_forecast(self):
    obj = self.make_loop(jr.OBSERVATIONS["late3"])
    obj.car.plant.x = jr.OBSERVED - 5.
    obj.evidence.signal.update(4., "red")
    for wait in (True, False):
      self.assertEqual(obj._forecast(4., 4., 0., wait), jr.junction.JunctionLoop._forecast(obj, 4., 4., 0., wait))
    self.assertFalse(obj.extra)


class TestResume(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.rows = read("junction_resume")
    cls.traces = {(r["observation"], r["plant"], r["method"], float(r["line_m"])): r for r in cls.rows}

  def test_shared_traces_have_consistent_grades(self):
    expected = set(product(jr.OBSERVATIONS, jr.junction.PLANTS, ("pace", "continue"), jr.STATIONS))
    self.assertEqual(set(self.traces), expected)
    self.assertEqual(len(self.rows), len(expected))
    for case, plant in product(jr.OBSERVATIONS, jr.junction.PLANTS):
      for method in ("pace", "continue"):
        group = [self.traces[case, plant, method, s] for s in jr.STATIONS]
        for k in ("observed_crossing_s", "continued_from_s", "released_s", "stop_s", "restart_s", "speed_at_end_kph"):
          self.assertEqual(len({r[k] for r in group}), 1)
        times = [float(r["crossing_s"] or "inf") for r in group]
        self.assertEqual(times, sorted(times))
        for r in group:
          self.assertEqual(r["before_green"] == "True", bool(r["crossing_s"]) and float(r["crossing_s"]) < jr.RED_END)
          self.assertAlmostEqual(float(r["gap_at_end_m"])-float(group[0]["gap_at_end_m"]), float(r["line_m"])-jr.STATIONS[0])
      for s in jr.STATIONS:
        a, b = (self.traces[case, plant, arm, s] for arm in ("pace", "continue"))
        self.assertEqual(a["observed_crossing_s"], b["observed_crossing_s"])
        for k in ("car_", "person_"):
          self.assertEqual(int(b[k+"hits"])-int(a[k+"hits"]), int(b[k+"added"])-int(b[k+"removed"]))
          self.assertLessEqual(int(b[k+"stopped"]), int(b[k+"hits"]))
        if not b["continued_from_s"]:
          self.assertEqual({k: a[k] for k in a if k != "method"}, {k: b[k] for k in b if k != "method"})

  def test_matches_preceding_counterexample(self):
    known = [r for r in read("junction_margin") if r["observation"] == "late3" and r["bias_m"] == "-4" and r["margin_m"] == "0"]
    self.assertEqual(len(known), 2)
    for r in known:
      observed = self.traces["late3", r["plant"], "pace", 36.]
      for k in r.keys() & observed.keys():
        self.assertEqual(r[k], observed[k])

  def test_observation_delay_reverses_the_tradeoff(self):
    for plant in jr.junction.PLANTS:
      early = self.traces["late3", plant, "continue", 36.]
      lost = self.traces["lost", plant, "continue", 36.]
      self.assertEqual(early["released_s"], "10.5")
      self.assertGreater(float(early["restart_s"]), 10.5)
      self.assertEqual((early["before_green"], early["person_hits"], early["car_hits"]), ("False", "0", "0"))
      self.assertEqual(lost["stop_s"], early["stop_s"])
      self.assertEqual((lost["released_s"], lost["restart_s"], lost["crossing_s"]), ("", "", ""))
      self.assertAlmostEqual(float(lost["gap_at_end_m"]), float(early["stop_gap_m"]))
      late = self.traces["late4", plant, "continue", 36.]
      self.assertEqual(late["before_green"], "True")
      self.assertLess(float(late["stop_gap_m"]), 0.)
      self.assertGreater(int(late["person_added"]), 0)
      self.assertGreater(int(late["car_added"]), 0)
      self.assertGreater(int(late["car_stopped"]), 0)
      for s in jr.STATIONS:
        missed, green = (self.traces[k, plant, "continue", s] for k in ("late5", "green"))
        self.assertEqual({k: v for k, v in missed.items() if k != "observation"},
                         {k: v for k, v in green.items() if k != "observation"})
