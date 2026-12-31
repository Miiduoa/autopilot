"""Regression checks for incomplete replays and post-impact samples."""
import unittest

import numpy as np

from openpilot.common.realtime import DT_MDL
from openpilot.tools.corolla_sim.long_sim import metrics, synthetic
from openpilot.tools.corolla_sim.run import summarize_long


class TestContactMetrics(unittest.TestCase):
  def setUp(self):
    self.sc = synthetic("test", "follow", 20., 10., 30., [0., 20.], [0., 0.])

  def trace(self, n: int) -> dict:
    t = np.arange(n) * DT_MDL
    return {"t": t, "lead": np.ones(n), "v": np.full(n, 10.), "v_lead": np.zeros(n), "a": np.zeros(n), "x": 10 * t, "gap": np.full(n, 30.)}

  def test_short_replay_collision_survives_filter(self):
    for n in (1, 50, 199):
      trace = self.trace(n)
      self.assertIsNone(metrics(self.sc, trace))
      trace["gap"][-1] = 0.3
      result = metrics(self.sc, trace)
      assert result is not None
      self.assertTrue(result["crash"])
      self.assertEqual(result["min_ttc"], 0.)
      self.assertAlmostEqual(result["min_gap"], .3)

  def test_post_contact_motion_does_not_affect_metrics(self):
    trace = self.trace(400)
    trace["gap"][211:] = -20.
    trace["a"][212:] = -15.
    result = metrics(self.sc, trace)
    assert result is not None
    self.assertTrue(result["crash"])
    self.assertEqual(result["min_ttc"], 0.)
    self.assertEqual(result["min_gap"], 0.)
    self.assertEqual(result["decel_max"], 0.)
    self.assertEqual(result["duration"], trace["t"][211])
    self.assertEqual(result["dist"], trace["x"][211])

  def test_zero_elapsed_time_has_no_rates(self):
    self.sc.v_ref = np.full(1, 10.)
    trace = self.trace(1)
    trace["gap"][0] = 0.
    trace["a"][0] = -1.
    result = metrics(self.sc, trace)
    assert result is not None
    self.assertEqual(result["duration"], 0.)
    self.assertEqual(result["dist_real"], 0.)
    self.assertEqual(result["brake_s"], 0.)
    result.update(group="real", tag="follow")
    summary = summarize_long([result])["real/ALL"]
    assert summary is not None
    self.assertEqual(summary["crashes"], 1)
    for key in ("progress", "brake_s_per_h", "harsh_s_per_h", "danger_s_per_h", "tailgate_s_per_h"):
      self.assertTrue(np.isnan(summary[key]))

  def test_distance_and_time_use_the_same_intervals(self):
    self.sc.v_ref = np.full(200, 10.)
    trace = self.trace(200)
    trace["a"][:] = -1.
    result = metrics(self.sc, trace)
    assert result is not None
    self.assertEqual(result["duration"], trace["t"][-1])
    self.assertEqual(result["brake_s"], result["duration"])
    self.assertAlmostEqual(result["dist_real"], result["dist"])

  def test_no_lead_no_contact(self):
    trace = self.trace(200)
    trace["lead"][:] = 0.
    trace["gap"][:] = np.nan
    result = metrics(self.sc, trace)
    assert result is not None
    self.assertFalse(result["crash"])
    self.assertTrue(np.isnan(result["min_gap"]))
