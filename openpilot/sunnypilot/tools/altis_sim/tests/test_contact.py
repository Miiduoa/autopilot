import unittest

import numpy as np

from openpilot.sunnypilot.tools.altis_sim.metrics import DT, evaluate


class TestContact(unittest.TestCase):
  def trace(self):
    t = np.arange(600) * DT
    return {"t": t, "gap": 50.01 - 10 * t, "lead_v": np.zeros_like(t),
            "x": 10 * t, "v": np.full_like(t, 10.), "a": np.zeros_like(t),
            "v_cruise": np.full_like(t, 15.), "permit_braking": np.zeros_like(t)}

  def test_post_contact_samples_cannot_change_score(self):
    out = self.trace()
    out["v"][502:] = 0.
    out["a"][502:] = -9.
    out["permit_braking"][502:] = 1.
    m = evaluate(out)
    self.assertTrue(m["collision"])
    self.assertAlmostEqual(m["duration"], 5.01)
    self.assertAlmostEqual(m["distance"], 50.1)
    self.assertEqual(m["impact_speed"], 10.)
    for k in ("min_gap", "min_ttc", "min_thw", "n_stops", "max_decel", "jerk_max", "gas_brake_switches_per_min"):
      self.assertEqual(m[k], 0., k)
    self.assertEqual(len(out["v"]), 600)

  def test_immediate_contact(self):
    out = self.trace()
    out["gap"][0] = 0.
    m = evaluate(out)
    self.assertTrue(m["collision"])
    self.assertEqual(m["duration"], 0.)
    self.assertTrue(np.isnan(m["gas_brake_switches_per_min"]))
    self.assertTrue(np.isnan(m["accel_reversals_per_min"]))
