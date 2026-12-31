"""Signed integrals and independent checks of the recorded synthetic recovery experiment."""
from itertools import product
import unittest

import numpy as np

from openpilot.tools.corolla_sil import rebound as rb
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


class TestBudget(unittest.TestCase):
  def test_fractional_steps_and_signs(self):
    t = np.arange(5) / 100.
    speed = np.array([0., -.02, .01, .01, -.03])
    # The initial acceleration is not applied to the first interval.
    accel = np.array([99., -2., 3., 0., -4.])
    for end, loss, gain in ((.005, -.036, 0.), (.01, -.072, 0.), (.015, -.072, .054), (.02, -.072, .108),
                            (.025, -.072, .108), (.03, -.072, .108), (.035, -.144, .108), (.04, -.216, .108)):
      with self.subTest(end=end):
        actual = rb.delta_budget(t, speed, accel, end)
        np.testing.assert_allclose(actual, (loss, gain), atol=1e-12, rtol=0.)
        self.assertAlmostEqual(sum(actual), np.interp(end, t, speed) * 3.6)

  def test_invalid_clock_shapes_and_integrals(self):
    t = np.arange(3) / 100.
    v, a = t.copy(), np.ones(3)
    for end in (0., -.01, .02001, np.inf, np.nan):
      with self.assertRaises(ValueError):
        rb.delta_budget(t, v, a, end)
    for clock, speed, accel in ((t[:0], v[:0], a[:0]), (t[:1], v[:1], a[:1]), (t[:, None], v[:, None], a[:, None]),
                                (t, v[:-1], a), (t, v, a[:-1]), (t + .001, v, a), (t * 2, v, a), (t[[0, 0, 2]], v, a),
                                (t, v * 2., a), (t, v, a * 2.), (t, v, np.array([np.nan, 1., 1.])),
                                (t, np.array([0., .01, np.inf]), a), (np.array([0., np.nan, .02]), v, a)):
      with self.assertRaises(ValueError):
        rb.delta_budget(clock, speed, accel, .01)

  def test_first_includes_zero_and_distinguishes_absence(self):
    self.assertIsNone(rb.first(np.zeros(3, dtype=bool)))
    self.assertEqual(rb.first(np.array([True, False, True])), 0.)
    self.assertEqual(rb.first(np.array([False, True, True])), .01)


def key(row):
  return int(row["initial_kph"]), row["plant"], float(row["range_m"])


class TestReboundEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.rows = read("rebound")
    cls.cases = {key(r): r for r in cls.rows}
    cls.prior = {(*key(r), r["method"]): r for r in read("recheck_control")}
    cls.sample = cls.cases[54, "nominal", 38.5]
    rows = read("rebound_timeline")
    cls.waiting = [r["waiting"] for r in rows]
    cls.d = {k: np.array([float(r[k]) for r in rows]) for k in rows[0] if k != "waiting"}

  def test_paired_grid_and_contact_budgets(self):
    self.assertEqual(len(self.rows), 28)
    self.assertEqual(set(self.cases), set(product((36, 54), ("nominal", "slow"), (34.9, 35., 35.01, 36.25, 37.25, 38.5, 39.75))))
    for case, row in self.cases.items():
      with self.subTest(case=case):
        own, ref = (self.prior[*case, method] for method in ("recheck", "none"))
        self.assertEqual((own["person_contact"], ref["person_contact"]), ("True", "True"))
        for k in ("run", "first_s", "contact_s", "impact_kph"):
          self.assertEqual(row[k], own[k])
        self.assertEqual(row["ticks"], own["active_ticks"])
        self.assertEqual(row["ref_s"], ref["contact_s"])
        n = {k: float(v) for k, v in row.items() if v and k not in ("run", "plant")}
        self.assertTrue(np.isfinite(list(n.values())).all())
        # Two independent contact times are rounded to 10 microseconds in the published tables.
        self.assertAlmostEqual(n["delta_ms"], 1000 * (n["contact_s"] - n["ref_s"]), delta=.01001)
        self.assertAlmostEqual(n["delta_kph"], n["impact_kph"] - float(ref["impact_kph"]), delta=1.1e-5)
        self.assertAlmostEqual(n["common_kph"], n["negative_kph"] + n["positive_kph"], delta=1.1e-5)
        self.assertAlmostEqual(n["delta_kph"], n["common_kph"] + n["end_time_effect_kph"], delta=1.1e-5)
        self.assertGreaterEqual(n["empty_peak_gain_kph"], max(0., n["common_kph"]))
        if not n["ticks"]:
          self.assertTrue(all(not row[k] for k in list(row)[list(row).index("sent"):]))
          for k in ("delta_ms", "delta_kph", "negative_kph", "positive_kph", "common_kph", "end_time_effect_kph", "empty_peak_gain_kph"):
            self.assertEqual(n[k], 0.)
          continue
        self.assertEqual(row["max_speed_loss_kph"], own["max_speed_loss_kph"])
        self.assertEqual(row["min_pcm"], own["empty_min_pcm"])
        self.assertLess(n["negative_kph"], 0.)
        self.assertGreater(n["positive_kph"], 0.)
        self.assertEqual(n["release_s"], 1.4)
        self.assertAlmostEqual(n["release_s"], n["first_s"] + n["ticks"] / 20.)
        self.assertEqual(n["sent"], sum(i % 3 == 0 for i in range(round(100 * n["first_s"]), 140)))
        self.assertTrue(0 <= n["positive_above_set_ticks"] <= n["positive_cruise_ticks"])
        for field, period in (("first_cruise_s", 5), ("first_pcm_s", 3), ("first_accel_s", 1), ("first_faster_s", 1)):
          if field == "first_faster_s" and not row[field]:
            continue
          self.assertTrue(n["release_s"] <= n[field] <= min(n["contact_s"], n["ref_s"]))
          self.assertAlmostEqual(n[field] * 100 / period, round(n[field] * 100 / period))

  def test_directions_for_changed_runs(self):
    changed = [r for case, r in self.cases.items() if r["run"] != self.prior[*case, "receipt"]["run"]]
    self.assertEqual(len(changed), 14)
    for field in ("delta_kph", "common_kph"):
      delta = np.array([float(r[field]) for r in changed])
      self.assertEqual((sum(delta > 0.), sum(delta < 0.)), (6, 8))
    # A higher speed at contact does not always mean an earlier contact.
    self.assertEqual(sum(float(r["delta_kph"]) > 0. and float(r["delta_ms"]) > 0. for r in changed), 2)

  def test_planning_and_transmission_clocks(self):
    d = self.d
    np.testing.assert_array_equal(d["tick"], np.arange(125, 351))
    self.assertTrue(all(np.isfinite(col).all() for col in d.values()))
    wait = (d["tick"] >= 130) & (d["tick"] < 140)
    self.assertEqual(self.waiting, [str(x) for x in wait])
    for k in ("raw", "after_boost", "cruise", "mpc", "v_used", "filter_after", "a_target", "source", "ref_a_target"):
      np.testing.assert_array_equal(d[k], np.repeat(d[k][::5], 5)[:len(wait)])
    np.testing.assert_array_equal(d["v_set"], 15.)
    np.testing.assert_allclose(d["raw"][::5], np.where(wait, -3., d["aEgo"] + .5)[::5], atol=1.1e-5, rtol=0.)
    np.testing.assert_array_equal(d["source"], np.where(wait, rb.lp.LongitudinalPlanSource.e2e, rb.lp.LongitudinalPlanSource.cruise))
    np.testing.assert_array_equal(d["a_target"], np.where(wait, d["after_boost"], d["cruise"]))
    np.testing.assert_array_equal(d["a_target"], np.minimum.reduce([d["after_boost"], d["cruise"], d["mpc"]]))
    np.testing.assert_array_equal(d["long_i"], 0.)
    np.testing.assert_array_equal(d["accel_cmd"], d["a_target"])
    used = (40 * d["filter_after"][:-5:5] + d["vEgo"][5::5]) / 41.
    after = d["v_used"][5::5] + .025 * (d["a_target"][:-5:5] + d["a_target"][5::5])
    np.testing.assert_allclose(d["v_used"][5::5], used, atol=1.1e-5, rtol=0.)
    np.testing.assert_allclose(d["filter_after"][5::5], after, atol=1.1e-5, rtol=0.)
    sent = d["tick"] % 3 == 0
    np.testing.assert_array_equal(d["acc_sent"], sent)
    np.testing.assert_array_equal(d["tick"][sent & wait], [132, 135, 138])
    for k in ("limited", "toyota_i", "pcm_cmd", "ref_pcm_cmd"):
      np.testing.assert_array_equal(np.diff(d[k])[~sent[1:]], 0.)
    limited = np.clip(d["accel_cmd"][1:], d["limited"][:-1] - .12, d["limited"][:-1] + .12)
    np.testing.assert_allclose(d["limited"][sent], limited[sent[1:]], atol=1.1e-5, rtol=0.)
    # The rate limit precedes the Toyota integrator and the 0.001 CAN quantization.
    np.testing.assert_allclose(d["pcm_cmd"], d["limited"] + d["toyota_i"], atol=.000511, rtol=0.)

  def test_release_to_first_faster_tick(self):
    d, row = self.d, self.sample
    end = min(float(row["contact_s"]), float(row["ref_s"]))
    tick = d["tick"]
    within = (tick >= 130) & (tick <= end * 100)
    after = within & (tick >= 140)
    planning = within & (tick % 5 == 0)
    wants = after & planning & (d["cruise"] > 0.) & (d["a_target"] == d["cruise"])
    dv = d["v_true"] - d["ref_v_true"]
    for field, mask, expected in (("first_cruise_s", wants, 140), ("first_pcm_s", (d["acc_sent"] > 0.) & (d["pcm_cmd"] > 0.), 150),
                                  ("first_accel_s", d["a_true"] > 0., 168), ("first_faster_s", dv > 0., 197)):
      self.assertEqual(tick[after & mask][0], expected)
      self.assertEqual(float(row[field]), expected / 100.)
    self.assertEqual(int(row["positive_cruise_ticks"]), wants.sum())
    self.assertEqual(int(row["positive_above_set_ticks"]), (wants & (d["vEgo"] >= d["v_set"])).sum())
    gap = (d["vEgo"] - d["v_used"])[planning]
    self.assertAlmostEqual(float(row["max_filter_gap"]), gap.max(), delta=1.1e-5)
    self.assertEqual(float(row["filter_gap_s"]), tick[planning][gap.argmax()] / 100.)
    for k, col in (("min_target", "a_target"), ("min_pcm", "pcm_cmd"), ("min_true", "a_true")):
      self.assertEqual(float(row[k]), d[col][within].min())
    self.assertAlmostEqual(float(row["max_speed_loss_kph"]), -dv[within].min() * 3.6, delta=4.2e-5)
    self.assertAlmostEqual(float(row["peak_jerk"]), np.max(np.abs(np.diff(d["a_true"][within]))) * 100., delta=.00101)

  def test_earlier_contact_interpolation_and_signed_area(self):
    d, row = self.d, self.sample
    t = d["tick"] / 100.
    end = min(float(row["contact_s"]), float(row["ref_s"]))
    bound = float(self.prior[54, "nominal", 38.5, "recheck"]["bound_m"])
    for prefix, field, method in (("", "contact_s", "recheck"), ("ref_", "ref_s", "none")):
      v, x = d[prefix + "v_true"], d[prefix + "x"]
      np.testing.assert_allclose(np.diff(v), .01 * d[prefix + "a_true"][1:], atol=1.1e-5, rtol=0.)
      np.testing.assert_allclose(np.diff(x), .005 * (v[:-1] + v[1:]), atol=1.1e-5, rtol=0.)
      hit = float(row[field])
      self.assertAlmostEqual(np.interp(hit, t, x), bound, delta=.0001)
      self.assertAlmostEqual(np.interp(hit, t, v) * 3.6, float(self.prior[54, "nominal", 38.5, method]["impact_kph"]), delta=3e-5)
    dv = d["v_true"] - d["ref_v_true"]
    np.testing.assert_array_equal(dv[t < 1.3], 0.)
    # Integrate the rounded samples only until the earlier endpoint, including its fractional step.
    weights = np.diff(np.minimum(t, end))
    da = (d["a_true"] - d["ref_a_true"])[1:]
    for k, part in (("negative_kph", np.minimum(da, 0.)), ("positive_kph", np.maximum(da, 0.))):
      self.assertAlmostEqual(float(row[k]), weights @ part * 3.6, delta=.0001)
    common = np.interp(end, t, dv) * 3.6
    self.assertAlmostEqual(float(row["common_kph"]), common, delta=4.2e-5)
    self.assertAlmostEqual(float(row["end_time_effect_kph"]), float(row["delta_kph"]) - common, delta=5e-5)
