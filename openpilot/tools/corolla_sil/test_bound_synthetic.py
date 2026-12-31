"""Synthetic history and scoring checks. Do not repeat the SIL to inspect the published evidence."""
from itertools import product
from types import SimpleNamespace
import unittest

import numpy as np

from openpilot.tools.corolla_sil import bound_selection as select, bound_synthetic as bs
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


def straight(speed):
  t = np.arange(601) / 100.
  return SimpleNamespace(t=t, cols={"x": t * speed, "v_true": np.full(len(t), speed), "a_true": np.zeros_like(t)})


class TestSyntheticBounds(unittest.TestCase):
  def test_only_the_replacement_changes_the_incoming_reports(self):
    old = bs.plan(None)
    self.assertEqual([(i, row) for i, row in enumerate(old.depths) if row], [(10, (27.,))])
    for case, z in (("passed", 12.), ("farther", 43.)):
      new = bs.plan(case)
      self.assertEqual([(i, row) for i, row in enumerate(new.depths) if row], [(10, (27.,)), (11, (z,))])
      for policy in select.POLICIES:
        dual = select.Dual(old, new, policy)
        lines = [select.ahead(dual.at(i, i / 2.), i / 2.) for i in range(121)]
        self.assertEqual(lines[:20], [None] * 20)
        np.testing.assert_allclose(np.array(lines[20:22], dtype=float), 25.2)
        np.testing.assert_allclose(np.array(lines[22:28], dtype=float), 41.2 if case == "farther" and policy == "restore" else 25.2)
        self.assertEqual(lines[28:30], [43. - 1.5 - .3 if case == "farther" else None] * 2)
        self.assertFalse(any(lines[30:]))

  def test_continuous_entry_interval_and_invalid_traversal(self):
    result = straight(10.)
    front = result.cols["x"] + bs.BUMPER
    low, high = bs.overlap(result.t, front)
    self.assertAlmostEqual(low, .92)
    self.assertAlmostEqual(high, 3.043)
    for t, expected in ((low-.0001, False), (low, True), (low+.0001, True), (high-.0001, True), (high, True), (high+.0001, False)):
      self.assertEqual(bs.score(bs.crossing(t * 100.), result, -bs.BUMPER)["contact"], expected)
    for invalid in (front[::-1], front[:-1], front / 3., np.full(len(front), np.nan)):
      with self.assertRaises(ValueError):
        bs.overlap(result.t, invalid)

  def test_fixed_crossing_and_standing_worlds_share_the_same_motion(self):
    for speed, side in ((10., False), (9.5, True)):
      trajectory = straight(speed)
      before = {k: v.copy() for k, v in trajectory.cols.items()}
      fields = bs.worlds(trajectory)
      self.assertAlmostEqual(fields["standing_s"], (27. - 1.5 - .3) / speed)
      self.assertAlmostEqual(fields["standing_kph"], speed * 3.6)
      self.assertEqual(fields["cross_310_kind"], "side" if side else None)
      self.assertEqual(fields["cross_310_s"], 3.1 if side else None)
      self.assertAlmostEqual(fields["front_at_310_m"], 3.1 * speed + 1.5)
      for label, gap in (("half", .5), ("one", 1.), ("five", 5.)):
        self.assertEqual(fields[f"rear_{label}_min_gap_m"], gap)
        self.assertIsNone(fields[f"rear_{label}_contact_s"])
      for k, v in before.items():
        np.testing.assert_array_equal(trajectory.cols[k], v)


class TestBoundEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.rows = read("bound_synthetic")
    cls.arms = {(r["plant"], r["case"], r["policy"]): r for r in cls.rows}

  def test_cases_and_scoring_grid(self):
    cases = [("none", "control"), ("near", "control"), *product(("passed", "farther"), ("reference", "restore", "nearest"))]
    self.assertEqual(set(self.arms), {(p, *case) for p, case in product(("nominal", "slow"), cases)})
    self.assertEqual(len(self.rows), len(self.arms))
    self.assertEqual(sum(r["reused"] == "False" for r in self.rows), 14)
    self.assertEqual(bs.ENTRIES, tuple(range(200, 401, 5)))
    for (plant, case, policy), row in self.arms.items():
      self.assertEqual(row["reused"], str(case == "farther" and policy == "restore"))
      self.assertEqual((row["can_invalid_ticks"], row["last_invalid_tick"], row["first_enabled_tick"]), ("1", "0", "51"))
      if case != "none":
        self.assertEqual(row["x_110_m"], self.arms[plant, "near", "control"]["x_110_m"])
      self.assertEqual(len(row["cross_mask"]), len(bs.ENTRIES))
      self.assertLessEqual(set(row["cross_mask"]), set("0FSOCR"))
      self.assertAlmostEqual(float(row["earliest_entry_s"]) + 1.6, float(row["standing_s"]), places=4)
      for t, code in zip(bs.ENTRIES, row["cross_mask"], strict=True):
        self.assertEqual(code != "0", float(row["earliest_entry_s"]) <= t/100. <= float(row["latest_entry_s"]))
      self.assertEqual(row["cross_mask"][bs.ENTRIES.index(310)], row["cross_310_kind"][:1].upper() or "0")
      for gap in ("half", "one", "five"):
        self.assertEqual(bool(row[f"rear_{gap}_contact_s"]), float(row[f"rear_{gap}_min_gap_m"]) == 0.)
        self.assertEqual(bool(row[f"rear_{gap}_closing_kph"]), bool(row[f"rear_{gap}_contact_s"]))

  def test_restore_and_nearest_do_not_renew_the_old_report(self):
    for plant in ("nominal", "slow"):
      near = self.arms[plant, "near", "control"]
      for case, policy in product(("passed", "farther"), ("reference", "restore", "nearest")):
        row = self.arms[plant, case, policy]
        changed = policy == "nearest" or (case == "passed" and policy == "restore")
        self.assertEqual(int(row["changed_ticks"]), 6 if changed else 0)
        self.assertEqual(row["first_change_s"], "1.1" if changed else "")
        self.assertEqual(row["line_110_m"], "25.2" if changed else "41.2" if case == "farther" else "")
        self.assertEqual(row["line_140_m"], "41.2" if case == "farther" else "")
        self.assertEqual(int(row["waiting_ticks"]), 10 if case == "farther" else 8 if changed else 2)
        if case == "passed" and changed:
          for k in ("empty_decel", "empty_x_m", "max_loss_kph", "standing_kph", "rear_half_min_gap_m", "cross_mask"):
            self.assertEqual(row[k], near[k])

  def test_restoring_the_near_line_reduces_standing_speed_but_adds_side_and_rear_contacts(self):
    for plant in ("nominal", "slow"):
      ref = self.arms[plant, "passed", "reference"]
      actual = self.arms[plant, "passed", "restore"]
      self.assertLess(float(actual["standing_kph"]), float(ref["standing_kph"]))
      self.assertGreater(float(actual["standing_kph"]), 0.)
      self.assertGreater(float(actual["empty_decel"]), float(ref["empty_decel"]))
      self.assertFalse(ref["rear_half_contact_s"])
      self.assertGreater(float(actual["rear_half_closing_kph"]), 0.)
      self.assertTrue(0. < float(actual["rear_one_min_gap_m"]) < float(ref["rear_one_min_gap_m"]))
      self.assertGreater(float(actual["rear_five_min_gap_m"]), 4.)
      # At lateral entry the reference rear has passed the person. The restored car still overlaps in Z.
      self.assertGreater(float(ref["front_at_310_m"]) - 4.63, 27. + .30)
      self.assertLess(float(actual["front_at_310_m"]) - 4.63, 27. + .30)
      self.assertGreater(float(actual["front_at_310_m"]), 27. - .30)
      self.assertFalse(ref["cross_310_s"])
      self.assertEqual((actual["cross_310_kind"], float(actual["cross_310_s"])), ("side", 3.1))
      phases = list(zip(bs.ENTRIES, ref["cross_mask"], actual["cross_mask"], strict=True))
      self.assertEqual([(t, b) for t, a, b in phases if a == "0" and b != "0"], [(305, "S"), (310, "S")])
      self.assertFalse(any(a != "0" and b == "0" for _, a, b in phases))
