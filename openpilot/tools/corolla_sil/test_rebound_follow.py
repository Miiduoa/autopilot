"""Analytic checks of the speed follower and the matched empty-road audit."""
from itertools import product
import unittest

import numpy as np

from openpilot.tools.corolla_sil.rebound_follow import follow, measure
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


class TestFollow(unittest.TestCase):
  def test_equal_speed_and_no_history(self):
    for speed in (0., 15.):
      v = np.full(101, speed)
      np.testing.assert_array_equal(follow(v, .5, 2.), v)
      self.assertEqual(measure(v, v, 2.),
                       {"min_gap_m": 2., "loss_m": 0., "min_s": 0., "contact": False, "contact_s": None, "closing_kph": None})
    np.testing.assert_array_equal(follow(np.arange(8., 1., -1.), 1.5, 1.), np.full(7, 8.))

  def test_delay_causality_and_acceleration_limits(self):
    v = np.full(201, 10.)
    v[31:81] = 5.
    rear = follow(v, .5, 1.)
    np.testing.assert_array_equal(rear[:81], np.full(81, 10.))
    self.assertAlmostEqual(rear[81], 9.99)
    self.assertAlmostEqual(rear[130], 9.5)
    self.assertAlmostEqual(rear[131], 9.515)
    v[81:] = 0.
    np.testing.assert_array_equal(rear[:131], follow(v, .5, 1.)[:131])

  def test_matching_a_speed_drop_and_gentle_braking(self):
    # Lead loses 2 m/s in 1 s. With .5 s delay and the same ramp the
    # follower gains 2*.5 m. Stretching the ramp to 2 s gains another 1 m.
    lead = np.maximum(8., 10. - 2. * np.arange(301) / 100.)
    for brake, loss, time in ((2.5, 1., 1.5), (1., 2., 2.5)):
      score = measure(lead, follow(lead, .5, brake), 5.)
      self.assertFalse(score["contact"])
      self.assertAlmostEqual(score["min_gap_m"], 5. - loss)
      self.assertAlmostEqual(score["loss_m"], loss)
      self.assertAlmostEqual(score["min_s"], time)

  def test_first_contact_under_braking(self):
    # Relative travel is -t² before the follower reacts. Later motion
    # cannot change this contact, which falls between sample times.
    lead = 10. - 2. * np.arange(101) / 100.
    rear = follow(lead, .5, 2.5)
    t = .305
    score = measure(lead, rear, t ** 2)
    self.assertTrue(score["contact"])
    self.assertAlmostEqual(score["contact_s"], t)
    self.assertAlmostEqual(score["closing_kph"], 2. * t * 3.6)
    self.assertEqual(score["min_gap_m"], 0.)
    self.assertEqual(score["loss_m"], t ** 2)
    self.assertEqual(score, measure(lead[:32], rear[:32], t ** 2))

  def test_minimum_tangency_and_two_crossings_within_one_tick(self):
    # Relative velocity -1 to +1, gap change -t+100 t² over a 10 ms interval.
    lead, rear = np.array([9., 11.]), np.array([10., 10.])
    safe = measure(lead, rear, .003)
    self.assertAlmostEqual(safe["min_gap_m"], .0005)
    self.assertAlmostEqual(safe["min_s"], .005)
    touch = measure(lead, rear, .0025)
    self.assertAlmostEqual(touch["contact_s"], .005)
    self.assertAlmostEqual(touch["closing_kph"], 0.)
    crossing = measure(lead, rear, .0016)
    self.assertAlmostEqual(crossing["contact_s"], .002)
    self.assertAlmostEqual(crossing["closing_kph"], .6 * 3.6)

  def test_first_contact_at_end_and_inside_tick(self):
    follower = np.full(2, 10.)
    self.assertAlmostEqual(measure(np.full(2, 9.), follower, .01)["contact_s"], .01)
    self.assertAlmostEqual(measure(np.full(2, 9.), follower, .004)["contact_s"], .004)
    # Initially pulling away, then closing. Travel = t-200 t².
    self.assertAlmostEqual(measure(np.array([11., 7.]), follower, .0048)["contact_s"], .008)

  def test_invalid_inputs(self):
    v = np.ones(2)
    for bad in (np.empty(0), -v, v[:, None], v * np.nan):
      with self.assertRaises(ValueError):
        follow(bad, .1, 1.)
      with self.assertRaises(ValueError):
        measure(v, bad, .5)
    for delay, limit in ((0., 1.), (.015, 1.), (.1, 0.), (.5, np.inf)):
      with self.assertRaises(ValueError):
        follow(v, delay, limit)
    for gap in (-1., 0., np.inf):
      with self.assertRaises(ValueError):
        measure(v, v, gap)


class TestFollowEvidence(unittest.TestCase):
  def test_unique_runs_and_paired_controls(self):
    saved = read("recheck_control")
    alerts = {r["run"]: r for r in saved if int(r["active_ticks"])}
    baseline = {(r["plant"], r["initial_kph"]): r["run"] for r in saved if r["method"] == "none"}
    self.assertEqual((len(alerts), len(baseline)), (22, 4))
    rows = read("rebound_follow")
    keys = {(r["run"], float(r["reaction_s"]), float(r["brake_limit"]), float(r["initial_gap_m"])) for r in rows}
    self.assertEqual(len(keys), len(rows))
    self.assertEqual(keys, {(run, delay, limit, gap) for run, delay, limit in product(alerts, (.5, 1.5), (.75, 2.5))
                            for gap in (.5, 1., 5., 1.5 * (int(alerts[run]["initial_kph"]) / 3.6))})
    references = {}
    for row in rows:
      source = alerts[row["run"]]
      for k in ("plant", "initial_kph", "range_m", "first_s", "active_ticks"):
        self.assertEqual(row[k], source[k])
      self.assertEqual(row["ref_run"], baseline[row["plant"], row["initial_kph"]])
      self.assertEqual(float(row["accel_limit"]), 1.5)
      key = (row["ref_run"], row["reaction_s"], row["brake_limit"], row["initial_gap_m"])
      values = {k: v for k, v in row.items() if k.startswith("ref_")}
      self.assertEqual(references.setdefault(key, values), values)
      for prefix in ("", "ref_"):
        self.assertAlmostEqual(float(row[prefix + "min_gap_m"]) + float(row[prefix + "loss_m"]), float(row["initial_gap_m"]), delta=1.1e-5)
        self.assertTrue(0. <= float(row[prefix + "min_s"]) <= 6.)
        hit = row[prefix + "contact"] == "True"
        self.assertEqual(hit, bool(row[prefix + "contact_s"]))
        self.assertEqual(hit, bool(row[prefix + "closing_kph"]))
        if hit:
          self.assertEqual(float(row[prefix + "min_gap_m"]), 0.)
          self.assertEqual(row[prefix + "contact_s"], row[prefix + "min_s"])
      self.assertAlmostEqual(float(row["extra_loss_m"]), float(row["loss_m"]) - float(row["ref_loss_m"]), delta=1.1e-5)

  def test_published_tailgating_cases(self):
    rows = read("rebound_follow")
    self.assertTrue(all(r["ref_contact"] == "False" for r in rows))
    self.assertTrue(all(float(r["extra_loss_m"]) > 0. for r in rows))
    hits = [r for r in rows if r["contact"] == "True"]
    self.assertEqual(hits, [r for r in rows if float(r["range_m"]) <= 35. and
                            float(r["reaction_s"]) == 1.5 and float(r["initial_gap_m"]) == .5])
    self.assertEqual(len(hits), 16)
    self.assertTrue(all(2.32 < float(r["contact_s"]) < 2.63 and 2.38 < float(r["closing_kph"]) < 2.64 for r in hits))
    self.assertEqual(max(float(r["loss_m"]) for r in rows), .94001)
    deferred = [r for r in rows if float(r["range_m"]) > 35.]
    self.assertEqual(len(deferred), 224)
    self.assertEqual(min(float(r["min_gap_m"]) for r in deferred), .0223)
    self.assertEqual(max(float(r["extra_loss_m"]) for r in deferred), .47577)
