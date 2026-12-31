"""Regression checks for continuous low-speed following and R42 front evidence."""
from itertools import product
import unittest

import numpy as np

from openpilot.tools.corolla_sil import pace_follow_rear as follow
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


def trace(values, gap=.012):
  lead = np.asarray(values, dtype=float)
  rear = np.ones(len(lead))
  return lead, rear, gap+follow.driver.distance(lead)-follow.driver.distance(rear)


class TestFollowing(unittest.TestCase):
  def test_shared_history_contact_excludes_all_arms(self):
    for gap in (.005, .01):
      history = trace([0.]*6, gap)
      info = follow.compare(dict.fromkeys(follow.NAMES, history), .01, .05, .01)
      self.assertAlmostEqual(info["pre_s"], gap)
      self.assertAlmostEqual(info["pre_kph"], 3.6)
      for field in ("use_m", "cut_s", "static_min_m", "roll_min_m", "close_min_m"):
        self.assertIsNone(info[field])

  def test_synchronous_minima_and_individual_first_contacts(self):
    records = {"static": trace([1.]*6), "roll": trace([1., 1., 1., 0., 0., 0.]), "close": trace([1., 1., 0., 0., 0., 0.])}
    info = follow.compare(records, .01, .05, .01)
    self.assertAlmostEqual(info["cut_s"], .027)
    self.assertAlmostEqual(info["close_hit_s"], .027)
    self.assertAlmostEqual(info["close_kph"], 3.6)
    self.assertAlmostEqual(info["roll_hit_s"], .037)
    self.assertAlmostEqual(info["roll_min_m"], .00955)
    self.assertAlmostEqual(info["static_min_m"], .012)
    shorter = follow.compare(records, .01, .025, .01)
    self.assertIsNone(shorter["close_hit_s"])
    self.assertAlmostEqual(shorter["close_min_m"], .002)
    self.assertAlmostEqual(shorter["close_end_m"], .002)
    self.assertAlmostEqual(shorter["cut_s"], .025)

  def test_reject_unpaired_histories(self):
    left, right = trace([1.]*6), trace([1.]*6)
    right[1][2] += .1
    with self.assertRaises(ValueError):
      follow.compare({"roll": left, "close": right}, .01, .05, .01)
    with self.assertRaises(ValueError):
      follow.compare({"roll": left, "close": left}, .015, .05, .01)
    with self.assertRaises(ValueError):
      follow.compare({"roll": left, "close": left}, .01, .06, .01)
    with self.assertRaises(ValueError):
      follow.compare({"roll": left, "close": trace([1.]*6, 1.)}, .01, .05, .01)

  def test_continuous_speed_threshold(self):
    steady = np.ones(701)
    braking = steady.copy()
    braking[101:] = 0.
    leads = {"static": steady, "roll": steady, "close": braking}
    interval = follow.bounds(leads, .5, 2.5, 1., 7.)
    self.assertAlmostEqual(interval["pre_m"], 0.)
    self.assertAlmostEqual(interval["roll_m"], 0.)
    self.assertAlmostEqual(interval["close_m"], .5+.2-.005)
    self.assertAlmostEqual(interval["width_m"], interval["close_m"])
    for delta in (-.001, .001):
      paths = follow.histories(leads, "speed", .5, 2.5, interval["close_m"]+delta)
      actual = follow.compare(paths, 1., 7., .5)
      self.assertEqual(actual["close_hit_s"] is not None, delta < 0.)
      self.assertIsNone(actual["roll_hit_s"])
      self.assertIsNone(actual["static_hit_s"])

  def test_spacing_matches_legacy_at_original_target(self):
    lead = np.r_[np.full(51, 5.), np.linspace(5., 0., 400), np.zeros(500), np.linspace(0., 1., 150), np.ones(500)]
    for lag, limit, gap in product((.5, 2.), (1., 2.5), (3., 9.)):
      expected = follow.driver.follow(lead, "spacing", lag, limit, gap)
      actual = follow.spacing(lead, lag, limit, gap, follow.driver.JAM)
      np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0.)
    for invalid in (0., -1., 9., float("nan")):
      with self.assertRaises(ValueError):
        follow.spacing(lead, 2., 2.5, 9., invalid)

  def test_no_gap_reset_at_restart(self):
    v = np.r_[np.full(101, 5.), np.linspace(5., 0., 301), np.zeros(400), np.linspace(0., 1., 150), np.ones(250)]
    paths = follow.histories({"roll": v, "close": v}, "speed", 1., 2.5, 9.)
    info = follow.compare(paths, 11., 12., 1.)
    self.assertAlmostEqual(info["pre_min_m"], 4.)
    self.assertAlmostEqual(info["use_m"], 5.)
    self.assertAlmostEqual(info["rear_mps"], 1.)
    self.assertAlmostEqual(info["close_min_m"], 5.)


class TestEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.front = read("pace_follow_front")
    cls.grid = read("pace_follow_grid")
    cls.bounds = read("pace_follow_bounds")
    cls.examples = read("pace_follow_examples")

  def test_stops_and_passage(self):
    response = {(row["cm"], row["mps"], row["mode"]): row for row in read("crossing_pace_response")}
    static = {row["cm"]: row for row in read("crossing_pace_late") if row["mode"] == "roll" and not row["start"]}
    self.assertEqual(len(self.front), 21)
    stopped = set()
    for row in self.front:
      k = row["cm"], row["mps"], row["mode"]
      if row["mode"] == "static":
        old = static.pop(row["cm"])
        self.assertEqual(row["mps"], "0.0")
      else:
        old = response.pop(k)
        self.assertEqual(row["use_s"], old["use_s"])
        self.assertEqual(row["peak_decel"], old["peak_decel"])
      for field in ("front_s", "tail_s", "result", "contact_s", "impact_kph", "end_m"):
        self.assertEqual(row[field], old[field])
      self.assertEqual(row["end_s"], row["contact_s"] or "35.0")
      self.assertEqual(row["result"], "P" if row["mps"] == "0.0" else "L")
      self.assertEqual(bool(row["stop2_s"]), float(row["min_mps"]) == 0.)
      if row["stop2_s"]:
        self.assertLess(float(row["room2_m"]), 0.)
        self.assertLess(float(row["front_s"]), float(row["stop2_s"]))
        self.assertLessEqual(float(row["stop2_s"]), float(row["end_s"]))
        stopped.add(k)
    self.assertFalse(response or static)
    self.assertEqual(stopped, set(product(("240", "900"), ("0.0", "1.5"), ("close",))))

  def test_standard_discrete_grid(self):
    self.assertEqual(len(self.grid), 18)
    self.assertEqual({(r["cm"], r["mps"], r["driver"]) for r in self.grid},
                     set(product(("240", "540", "900"), ("0.0", "1.5", "3.0"), ("speed", "spacing"))))
    for row in self.grid:
      self.assertEqual(int(row["early"]), 33 if row["driver"] == "speed" else 31)
      self.assertEqual(int(row["early"])+int(row["eligible"]), 128)
      self.assertEqual(row["static_hits"], "0" if row["mps"] == "0.0" else "")
      self.assertEqual(row["roll_hits"], "0")
      self.assertEqual(row["close_hits"], "0")
      self.assertGreater(float(row["close_min_m"]), 0.)

    still = [r for r in self.grid if r["mps"] == "0.0"]
    self.assertEqual(sum(int(r["static_roll_loss_cm1"]) for r in still), 565)
    self.assertEqual(sum(int(r["static_close_loss_cm1"]) for r in still), 576)
    self.assertEqual(sum(int(r["roll_close_loss_cm1"]) for r in self.grid if r not in still), 1139)

  def test_witnesses_for_each_interval(self):
    def key(row):
      return row["cm"], row["mps"], row["lag_s"], row["cap"]
    self.assertEqual(len(self.bounds), 144)
    self.assertEqual(len({key(row) for row in self.bounds}), 144)
    witnesses = {key(r): r for r in self.examples if r["series"] == "mid"}
    self.assertEqual(len(witnesses), 10)
    self.assertEqual(sum(int(r["mps"] == "0.0") for r in witnesses.values()), 6)
    self.assertTrue(all(r["cm"] == "240" and r["mps"] != "3.0" for r in witnesses.values()))
    for row in self.bounds:
      lower = max(float(row[k] or 0.) for k in ("pre_m", "static_m", "roll_m"))
      upper = float(row["close_m"])
      self.assertAlmostEqual(max(0., upper-lower), float(row["width_m"]), delta=1.1e-5)
      if float(row["width_m"]) > 0.:
        sample = witnesses.pop(key(row))
        self.assertAlmostEqual(float(sample["initial_m"]), (lower+upper)/2., delta=1.1e-5)
        self.assertFalse(sample["pre_kph"] or sample["roll_hit_s"] or sample["static_hit_s"])
        self.assertEqual(sample["cut_s"], sample["close_hit_s"])
        self.assertLessEqual(float(sample["cut_s"]), float(sample["end_s"]))
        self.assertGreater(float(sample["roll_end_m"]), 0.)
        self.assertEqual(float(sample["close_end_m"]), 0.)
    self.assertFalse(witnesses)

  def test_matched_glitch_and_crossing(self):
    gap = {r["mps"]: r for r in self.examples if r["series"] == "gap" and r["initial_m"] == "7.25"}
    self.assertEqual(set(gap), {"0.0", "1.5", "3.0"})
    self.assertEqual(gap["0.0"]["close_hit_s"], "19.6875")
    self.assertEqual(gap["0.0"]["close_kph"], "1.44403")
    self.assertEqual(gap["0.0"]["static_end_m"], "0.69033")
    self.assertEqual(gap["0.0"]["roll_end_m"], "0.34809")
    self.assertEqual(gap["0.0"]["close_hit_s"], gap["1.5"]["close_hit_s"])
    self.assertFalse(gap["3.0"]["close_hit_s"])
    self.assertEqual(gap["3.0"]["cut_s"], "19.2")
    for row in gap.values():
      self.assertEqual(row["pre_min_m"], "0.05926")
      self.assertEqual(row["use_m"], "0.5734")

  def test_parameter_sensitivity(self):
    false = [r for r in self.examples if r["cm"] == "240" and r["mps"] == "0.0"]
    jam = {r["jam_m"]: r for r in false if r["series"] == "jam"}
    self.assertEqual({k for k, r in jam.items() if r["close_hit_s"]}, {"0.25", "0.3", "0.35"})
    self.assertEqual(jam["0.4"]["close_min_m"], "0.02576")
    self.assertEqual(jam["1.5"]["close_min_m"], "0.79021")
    changes = {(r["lag_s"], r["cap"]): r for r in false if r["series"] == "reaction"}
    self.assertEqual(len(changes), 4)
    self.assertEqual({k for k, r in changes.items() if r["pre_kph"]}, {("0.6", "1.0"), ("0.5", "0.95")})
    for r in self.examples:
      if r["pre_kph"]:
        self.assertTrue(all(not r[k] for k in ("use_m", "cut_s", "static_min_m", "roll_min_m", "close_min_m")))
      else:
        self.assertGreater(float(r["use_m"]), 0.)
        self.assertLessEqual(float(r["cut_s"]), float(r["end_s"]))
        self.assertFalse(r["roll_hit_s"] or r["static_hit_s"])


if __name__ == "__main__":
  unittest.main()
