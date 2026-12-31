import unittest

from openpilot.sunnypilot.tools.altis_sim.compare_hold import paired


class TestCompareHold(unittest.TestCase):
  def setUp(self):
    self.stock = {"scenario": "a", "plant": "slow", "config": "stock", "tags": ["beyond_acc"],
                  "collision": False, "impact_speed": 0., "min_gap": 1.5, "stop_gap_min": float("nan"),
                  "launch_delay": float("nan"), "n_stops": 0, "restops": 0}
    self.light = dict(self.stock, config="light_hold", collision=True, impact_speed=5., min_gap=0.)

  def compare(self, *rows):
    return paired(rows, {"a": ["beyond_acc"]}, ["slow"])

  def test_missing_duplicate_and_inconsistent(self):
    for rows in ((self.stock,), (self.stock, self.stock), (self.stock, self.light, self.light),
                 (self.stock, dict(self.light, tags=[])), (self.stock, dict(self.light, min_gap=1.))):
      with self.assertRaises(ValueError):
        self.compare(*rows)

  def test_contact_and_absent_values(self):
    row, = self.compare(self.light, self.stock)
    self.assertTrue(row["beyond_acc"])
    self.assertIsNone(row["stock_impact_rel_kph"])
    self.assertIsNone(row["stock_launch_delay"])
    self.assertEqual(row["light_hold_impact_rel_kph"], 18.)
