"""Report isolation and evidence checks, without re-running a vehicle loop."""
from itertools import product
from types import SimpleNamespace
import unittest

import numpy as np

from openpilot.tools.corolla_sil import factor_onset as probe
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


class TestOnset(unittest.TestCase):
  def test_only_extra_boxes_change_even_with_simultaneous_reports(self):
    frames = np.array([914, 917, 917, 920, 930, 930, 931, 932, 934])
    original = np.array([True, True, False, False, True, False, False, False, False])
    confirmed = np.ones(len(frames), dtype=bool)
    confirmed[-1] = False
    arms = list(probe.variants(frames, original, confirmed))
    self.assertEqual(len({mask.tobytes() for _, mask in arms}), 12)
    for rest, mask in arms:
      self.assertTrue(mask[original].all())
      self.assertEqual(mask[-2], rest)
      self.assertFalse(mask[-1])
    np.testing.assert_array_equal(arms[0][1], original)
    self.assertTrue(any(np.array_equal(m, confirmed) for _, m in arms))
    confirmed[1] = False
    with self.assertRaises(ValueError):
      list(probe.variants(frames, original, confirmed))

  def test_missing_or_ambiguous_first_addition_is_rejected(self):
    for frames in ([920, 930, 931], [917, 917, 920, 930, 931], [910, 917, 920, 930, 931]):
      a = np.array(frames)
      with self.assertRaises(ValueError):
        list(probe.variants(a, a < 0, a > 0))

  def test_lag_changes_only_geometry_at_a_common_entry(self):
    t = np.arange(101) / 100.
    path = SimpleNamespace(t=t, cols={"x": 10. * t, "v_true": np.full_like(t, 10.)})
    gt = np.zeros((11, 11))
    gt[:, 0] = np.arange(11)
    gt[:, 1] = 86
    gt[:, 6] = np.arange(11) / 10. - 1.875
    gt[:, 8] = 5.
    before = gt.copy()
    ordinary = probe.score(gt, path, 0., .675, 5.)
    shifted = probe.score(gt, path, probe.SHIFT, .675, 5.)
    self.assertEqual((ordinary["contact_id"], ordinary["contact_type"]), (86, "side"))
    self.assertFalse(shifted["contact"])
    self.assertAlmostEqual(ordinary["rear_overlap_m"] - shifted["rear_overlap_m"], probe.SHIFT * 10.)
    np.testing.assert_array_equal(gt, before)
    np.testing.assert_array_equal(path.cols["x"], 10. * t)


class TestOnsetEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.rows = read("factor_onset")
    cls.arms = {(r["rest"], *(int(r[f"f{f}"] == "True") for f in probe.FRAMES)): r for r in cls.rows}

  def test_published_anchors_and_shift(self):
    prior = next(r for r in read("occupancy_replay") if
                 (r["run"], r["pose"], r["before"], r["after"]) == ("104", "integrated", "original", "confirmed"))
    for name, value, field in (("original", 0, "prior_ms"), ("confirmed", 1, "final_ms")):
      row = self.arms[name, value, value, value, value]
      saved = next(r for r in read("crossing_checked") if r["run"] == "104" and r["extended"] == str(bool(value)))
      self.assertEqual(row["contact_lags_ms"], prior[field])
      self.assertEqual(row["entry_s"], saved["contact_s"])
      self.assertEqual(row["entry_kph"], saved["impact_kph"])
      self.assertEqual(row["shift_ms"], prior["added_lag_ms"])
      self.assertEqual(row["shift_contact"], str(bool(value)))
      if value:
        self.assertEqual(row["first_change_s"], saved["first_difference_s"])
        self.assertEqual(row["shift_entry_s"], prior["added_time_s"])
        self.assertEqual(row["shift_entry_kph"], prior["added_speed_kph"])

  def test_removal_and_single_additions(self):
    self.assertEqual(len(self.rows), 12)
    self.assertEqual(len(self.arms), 12)
    for rest, later in (("original", 0), ("confirmed", 1)):
      for a, b in product((0, 1), repeat=2):
        row = self.arms[rest, a, b, later, later]
        self.assertEqual(row["shift_contact"], str(bool(a or b)))
      for only930 in (0, 1):
        row = self.arms[rest, later, later, only930, 1 - only930]
        self.assertEqual(row["shift_contact"], str(bool(later)))
    for r in self.rows:
      self.assertEqual((r["contact_id"], r["contact_type"]), ("86", "side"))
      self.assertEqual(r["first86_s"], "1.9")
      self.assertEqual(r["shift_contact"] == "True", float(r["shift_rear_overlap_m"]) >= 0.)
      if r["f917"] == "True" or r["f920"] == "True":
        self.assertEqual(r["new_frame"], "917" if r["f917"] == "True" else "920")
        self.assertEqual(r["new_owner"], "86")
        self.assertAlmostEqual(float(r["lead_s"]) + float(r["first_change_s"]), float(r["entry_s"]))
        self.assertAlmostEqual(float(r["shift_lead_s"]) + float(r["first_change_s"]), float(r["shift_entry_s"]))

  def test_line_change_precedes_or_coincides_with_command_change(self):
    for r in self.rows:
      command = tuple(r[k + "_s"] for k in ("a_target", "accel_cmd", "pcm_cmd", "a_true", "v_true"))
      self.assertEqual(r["last86_s"], "2.7")
      if r["f917"] == r["f920"] == "False":
        self.assertEqual((r["first_change_s"], r["changed_ticks"]), ("", "0"))
        self.assertEqual(command, ("",) * 5)
        continue
      self.assertEqual(command, ("2.5", "2.5", "2.52", "2.58", "2.58"))
      self.assertAlmostEqual(float(r["first_change_s"]), (int(r["new_frame"]) - 900 + 5) / 10.)
      if r["f917"] == "True":
        self.assertEqual((r["old_frame"], r["old_owner"], r["changed_ticks"]), ("916", "86", "8"))
        self.assertGreater(float(r["new_range_m"]), float(r["old_range_m"]))
        self.assertAlmostEqual(float(r["new_range_m"]) - float(r["old_range_m"]),
                               float(r["new_depth_m"]) - float(r["old_depth_m"]), delta=2.1e-5)
      else:
        self.assertEqual((r["old_frame"], r["old_owner"], r["changed_ticks"]), ("", "", "2"))
