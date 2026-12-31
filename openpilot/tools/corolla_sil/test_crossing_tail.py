"""Check the independent post-stop resets and both halves of the near-tangent example."""
import math
import unittest

import numpy as np

from openpilot.tools.corolla_sil import crossing_tail as tail
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


class TestStoppedFollower(unittest.TestCase):
  def test_ramp_and_final_fraction(self):
    self.assertEqual(tail.analytic(1., .5), (.5, 1.))
    distance, speed = tail.analytic(1., 1.7)
    self.assertAlmostEqual(distance, 1.65)
    self.assertAlmostEqual(speed, .5)
    # The discrete follower spreads a residual 0.01 m/s over a full final tick.
    distance, speed = tail.analytic(.01, 1.505)
    self.assertAlmostEqual(speed, .005)
    self.assertAlmostEqual(distance, .0150375)
    self.assertAlmostEqual(tail.analytic(.01, 2.)[0], .01505)

  def test_invalid_assumptions(self):
    for v in (-1., math.nan, math.inf):
      with self.assertRaises(ValueError):
        tail.analytic(v, 0.)
      with self.assertRaises(ValueError):
        tail.analytic(0., v)
    for lead in (np.array([0., .02, 0.]), np.zeros(10)):
      with self.assertRaises(ValueError):
        tail.follower(lead, 1.)

  def test_first_touch_and_stationary_endpoint(self):
    stationary = np.zeros(601)
    for v in (0., .01, .25, .61519, 1.):
      speeds, distance = tail.follower(stationary, v)
      np.testing.assert_array_equal(speeds[:151], np.full(151, v))
      np.testing.assert_array_equal(stationary, np.zeros(601))
      r = tail.measure(stationary, (speeds, distance), distance+.0001, 900, "test")
      self.assertAlmostEqual(r["test_gap_m"], .0001)
      self.assertIsNone(r["test_hit_s"])
      if v > 0.:
        r = tail.measure(stationary, (speeds, distance), distance, 900, "test")
        self.assertAlmostEqual(r["test_hit_s"], 10.5+math.ceil(v/.025)*.01)
        self.assertAlmostEqual(r["test_closing_kph"], 0.)

  def test_reaction_and_braking(self):
    lead = np.zeros(601)
    prepared = tail.follower(lead, 1.)
    for gap, hit, speed in ((1., 10., 3.6), (1.5, 10.5, 3.6), (1.65, 10.7, 1.8)):
      r = tail.measure(lead, prepared, gap, 900, "test")
      self.assertAlmostEqual(r["test_hit_s"], hit)
      self.assertAlmostEqual(r["test_closing_kph"], speed)


class TestTailEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.rows = read("crossing_tail")
    cls.table = {(r["plant"], int(r["delay"]), round(float(r["reset_s"])*100), float(r["initial_m"])): r for r in cls.rows}

  def test_coverage_and_prior(self):
    expected = {(*pair, tick, gap) for pair in tail.sil.grid() for tick in tail.RESETS for gap in tail.GAPS}
    expected |= {(*tail.FOCUS, gap) for gap in tail.EXTRA}
    self.assertEqual(len(self.rows), 494)
    self.assertEqual(set(self.table), expected)
    prior = [r for r in read("crossing_side_rear") if r["scene"] == "linger" and r["rule"] == "buffer"]
    self.assertEqual(len(prior), 4)
    for saved in prior:
      row = self.table[saved["plant"], int(saved["delay"]), 900, 1.]
      for field in saved.keys() & row.keys():
        self.assertEqual(saved[field], row[field])

  def test_same_and_fixed_controls(self):
    for (plant, delay, tick, gap), r in self.table.items():
      self.assertEqual(float(r["same_kph"]), 0.)
      self.assertEqual(float(r["same_gap_m"]), gap)
      self.assertFalse(r["same_hit_s"] or r["same_closing_kph"])
      ref = self.table[plant, delay, 900, gap]
      for k in ("kph", "gap_m", "closing_kph"):
        self.assertEqual(r["fixed_"+k], ref["watch_"+k])
      if ref["watch_hit_s"]:
        self.assertAlmostEqual(float(r["fixed_hit_s"])-tick/100., float(ref["watch_hit_s"])-9.)
      else:
        self.assertFalse(r["fixed_hit_s"])

  def test_contact_counts_and_phases(self):
    for gap, first, n_reaction in ((.8, 893, 26), (1., 901, 17), (1.2, 908, 9)):
      for pair in tail.sil.grid():
        rows = [self.table[*pair, tick, gap] for tick in tail.RESETS]
        hits = [r for r in rows if r["watch_hit_s"]]
        if pair != tail.FOCUS[:2]:
          self.assertFalse(hits)
          continue
        self.assertEqual([round(float(r["reset_s"])*100) for r in hits], list(range(first, 921)))
        self.assertEqual(sum(r["phase"] == "reaction" for r in hits), n_reaction)
        for r in hits:
          self.assertEqual(float(r["watch_gap_m"]), 0.)
          self.assertLess(float(r["watch_margin_mm"]), 0.)
          self.assertEqual(float(r["watch_hit_s"])-float(r["reset_s"]) < tail.REACTION, r["phase"] == "reaction")
          self.assertGreater(float(r["watch_closing_kph"]), 0.)

  def test_one_tick_and_one_millimetre(self):
    focus = self.table[*tail.FOCUS, 1.]
    later = self.table["nominal", 2, 901, 1.]
    self.assertAlmostEqual(float(focus["watch_margin_mm"]), 1.50002)
    self.assertFalse(focus["watch_hit_s"])
    self.assertEqual((later["watch_hit_s"], later["watch_closing_kph"]), ("10.61892", "1.29044"))
    touch, miss = (self.table[*tail.FOCUS, gap] for gap in tail.EXTRA)
    self.assertEqual((touch["watch_hit_s"], touch["watch_closing_kph"]), ("10.72668", "0.17455"))
    self.assertAlmostEqual(float(miss["watch_margin_mm"]), .50002)
    self.assertFalse(miss["watch_hit_s"])
