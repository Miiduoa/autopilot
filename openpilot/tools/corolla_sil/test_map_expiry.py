"""Causal replay tests for map packet timing, publisher recovery and paired evidence."""
from collections import Counter
import csv
from itertools import product
import math
from pathlib import Path
import unittest

from openpilot.tools.corolla_sil import map_expiry as me


def feed(monitor, start, stop, stamp, velocity=25., target=80., error=0.):
  for tick in range(start, stop):
    monitor.observe(tick, velocity, me.Reading(stamp, 25., target / 3.6, 500. - 25. * stamp / 20. + error))


class TestMapExpiry(unittest.TestCase):
  def test_strict_age_thresholds_and_approach(self):
    m = me.Monitor()
    feed(m, 0, 20, 0)
    feed(m, 20, 61, 20)
    self.assertFalse(m.first)
    feed(m, 61, 164, 20)
    self.assertEqual(m.first, {"gap": 61})
    feed(m, 164, 221, 20)
    self.assertEqual(m.first, {"gap": 61, "watch": 164})
    self.assertEqual(m.reason, "gap")
    self.assertAlmostEqual(m.estimate or 0., 295.)
    feed(m, 221, 222, 20)
    self.assertEqual(m.first["ttl"], 221)

  def test_fresh_stamps_do_not_mean_distance_is_current(self):
    m = me.Monitor()
    for s in range(9):
      feed(m, s * 20, (s + 1) * 20, s * 20, error=25. * max(0, s - 1))
      self.assertEqual(m.strikes, max(0, s - 1))
    self.assertEqual(m.first, {"progress": 60, "watch": 164})
    self.assertEqual(m.reason, "progress")
    self.assertAlmostEqual(m.estimate or 0., 295.)
    feed(m, 180, 200, 180)
    self.assertEqual(m.strikes, 0)

  def test_spike_recovery_and_strict_residual(self):
    m = me.Monitor()
    feed(m, 0, 20, 0)
    feed(m, 20, 40, 20, error=8.)
    self.assertEqual(m.strikes, 0)
    feed(m, 40, 60, 40, error=16.01)
    self.assertEqual(m.strikes, 1)
    feed(m, 60, 80, 60, error=8.)
    self.assertEqual(m.strikes, 0)
    self.assertFalse(m.first)
    # Even a large apparent change within 10 m of travel is insufficient.
    slow = me.Monitor()
    feed(slow, 0, 20, 0, velocity=9.)
    feed(slow, 20, 40, 20, velocity=9., error=45.)
    self.assertEqual(slow.strikes, 0)
    edge = me.Monitor()
    feed(edge, 0, 20, 0, velocity=10.)
    feed(edge, 20, 40, 20, velocity=10., error=25.)
    self.assertEqual(edge.strikes, 1)

  def test_progress_uses_travel_not_latest_speed_times_age(self):
    m = me.Monitor()
    # Speed rises from 5 to 25 m/s, then stays fixed. The first second covers 15 m.
    for tick in range(41):
      stamp = tick // 20 * 20
      remaining = {0: 500., 20: 485., 40: 460.}[stamp]
      m.observe(tick, min(25., 5. + tick), me.Reading(stamp, 25., 80. / 3.6, remaining))
      self.assertEqual(m.strikes, 0)
    self.assertAlmostEqual(m.traveled, 40.)
    self.assertFalse(m.first)

  def test_no_request_before_need_or_after_recovery(self):
    for velocity, limit in ((20., 80.), (25., 0.), (25., 90.), (25., 100.)):
      m = me.Monitor()
      feed(m, 0, 350, 0, velocity, limit)
      self.assertIn("ttl", m.first)
      self.assertNotIn("watch", m.first)
    m = me.Monitor()
    feed(m, 0, 160, 0)
    for s in range(8, 15):
      feed(m, s * 20, (s + 1) * 20, s * 20)
    self.assertEqual(m.first, {"gap": 41})

  def test_rejects_unmodeled_clocks(self):
    for tick, stamp, speed in ((1, 1, 25.), (0, 1, 25.), (0, -1, 25.), (0, 0, math.nan)):
      with self.assertRaises(ValueError):
        feed(me.Monitor(), tick, tick + 1, stamp, velocity=speed)

  def test_fixed_bias_is_invisible_to_progress_check(self):
    m = me.Monitor()
    for second in range(20):
      feed(m, second * 20, (second + 1) * 20, second * 20, error=80.)
    self.assertFalse(m.first)

  def test_publisher_restarts_with_a_new_measurement(self):
    # Exercise only the feed with a fixed synthetic 25 m/s trajectory.
    for scene, repair, restored in (("drop", "watch5", 14), ("drop", "ttl5", 17), ("freeze", "watch5", 14)):
      with self.subTest(scene=scene, repair=repair), me.sim.isolated_params():
        loop = me.MapReplay("nominal", scene, repair)
        loop.measured = 25.
        for tick in range(restored * me.HZ + 1):
          t = tick / me.HZ
          loop.car.plant.x = 25. * t
          packet, age = loop._map_data(t)
          if 2. <= t < restored:
            self.assertEqual(packet.speedLimitAheadDistance, 475.)
            self.assertAlmostEqual(age, t - (1. if scene == "drop" else int(t)))
            self.assertIsNone(loop.back)
          elif t == restored:
            self.assertEqual(loop.back, tick)
            self.assertEqual(age, 0.)
            self.assertEqual(packet.speedLimitAheadDistance, 500. - 25. * restored)


class TestMapExpiryEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    path = Path(__file__).resolve().parents[3] / "docs/altis/research/map_expiry.csv"
    with path.open(newline="") as f:
      cls.rows = list(csv.DictReader(f))
    cls.by_trial = {(row["plant"], row["scene"], row["repair"]): row for row in cls.rows}

  def test_grid_and_timing(self):
    expected = {(plant, scene, repair) for plant, scene in product(me.PLANTS, me.FAULTS)
                for repair in ("none", *me.REPAIRS.get(scene, ()))}
    self.assertEqual(len(self.rows), 26)
    self.assertEqual(set(self.by_trial), expected)
    for (plant, scene, repair), row in self.by_trial.items():
      self.assertEqual(float(row["sign_kph"]) > 82.5, bool(int(row["over"])))
      self.assertEqual(row["ttl_s"], row["invalid_s"])
      for field in ("gap_s", "progress_s", "ttl_s", "watch_s"):
        if row[field]:
          self.assertLess(float(row[field]), float(row["sign_s"]))
      if row["watch_s"]:
        self.assertAlmostEqual(float(row["lead_s"]), float(row["sign_s"]) - float(row["watch_s"]), places=4)
        self.assertGreaterEqual(float(row["watch_s"]), float(row[row["why"] + "_s"]))
        self.assertAlmostEqual(float(row["actual_m"]), float(row["expected_m"]), delta=.2)
      if repair != "none":
        original = self.by_trial[plant, scene, "none"]
        for field in ("watch_s", "why", "expected_m", "actual_m", "progress_s", "gap_s"):
          self.assertEqual(row[field], original[field])
        trigger = float(row[repair[:-1] + "_s"])
        restored = float(row["restored_s"])
        self.assertEqual(restored, math.ceil(trigger + int(repair[-1])))
        self.assertGreaterEqual(float(row["cmd_change_s"]), restored)
        self.assertLess(float(row["cmd_change_s"]), float(row["decel_s"]))
        self.assertLess(float(row["sign_kph"]), float(original["sign_kph"]))

  def test_reference_and_recovery_limits(self):
    for plant in me.PLANTS:
      fresh = self.by_trial[plant, "fresh", "none"]
      self.assertLessEqual(float(fresh["sign_kph"]), 82.5)
      self.assertGreater(float(fresh["sign_kph"]), 80.)
      self.assertEqual(fresh["lower_s"], "14.2")
      self.assertFalse(fresh["watch_s"])
      for scene in ("drop", "freeze"):
        base = self.by_trial[plant, scene, "none"]
        self.assertGreater(float(base["sign_kph"]), 88.)
        self.assertEqual(float(base["lower_s"]), 24.)
        self.assertEqual(base["why"], "gap" if scene == "drop" else "progress")
        self.assertEqual(base["invalid_s"], "11.05" if scene == "drop" else "")
        self.assertEqual(base["watch_s"], "8.2")
        self.assertLess(float(base["sign_s"]), float(base["lower_s"]))
        fast = self.by_trial[plant, scene, "watch5"]
        self.assertEqual(fast["restored_s"], "14.0")
        self.assertEqual(fast["sign_kph"], fresh["sign_kph"])
        self.assertEqual(fast["lower_s"], fresh["lower_s"])
      self.assertEqual(self.by_trial[plant, "drop", "ttl2"]["sign_kph"], fresh["sign_kph"])
      self.assertEqual(self.by_trial[plant, "drop", "ttl5"]["restored_s"], "17.0")
      self.assertEqual(self.by_trial[plant, "late", "watch2"]["watch_s"], "15.0")
      for scene, repair in (("drop", "ttl5"), ("drop", "watch9"), ("late", "watch2")):
        self.assertEqual(self.by_trial[plant, scene, repair]["over"], "1")

  def test_unnecessary_and_missed_requests(self):
    # Without the distance check the earlier anomaly triggers immediately.
    baselines = [dict(r, either=min((r[k] for k in ("gap_s", "progress_s") if r[k]), key=float, default=""))
                 for r in self.rows if r["repair"] == "none"]
    self.assertEqual(len(baselines), 14)
    for field, detected, unnecessary, in_time in (("ttl_s", 2, 0, 0), ("gap_s", 2, 4, 2),
                                                 ("progress_s", 4, 0, 2), ("either", 6, 4, 4), ("watch_s", 6, 2, 4)):
      events = Counter((int(r["over"]), bool(r[field])) for r in baselines)
      self.assertEqual(events, Counter({(1, True): detected, (1, False): 8 - detected, (0, True): unnecessary, (0, False): 6 - unnecessary}))
      # Timing comparison only. Does a five-second restart fit before the normal resolver switch?
      early = [r for r in baselines if r["over"] == "1" and r[field] and
               math.ceil(float(r[field]) + 5.) <= float(self.by_trial[r["plant"], "fresh", "none"]["lower_s"])]
      self.assertEqual(len(early), in_time)
    for plant in me.PLANTS:
      self.assertFalse(self.by_trial[plant, "brief", "none"]["watch_s"])
      self.assertEqual(self.by_trial[plant, "pulse", "none"]["over"], "0")
      self.assertEqual(self.by_trial[plant, "pulse", "none"]["watch_s"], "11.05")
      self.assertEqual(self.by_trial[plant, "shift", "none"]["over"], "1")
      self.assertFalse(self.by_trial[plant, "shift", "none"]["watch_s"])
