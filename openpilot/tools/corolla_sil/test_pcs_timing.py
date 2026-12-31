import unittest

from openpilot.tools.corolla_sil.pcs_timing import sweep


class TestPCSTiming(unittest.TestCase):
  def test_synchronous(self):
    for duration in (1, 10, 100):
      r = sweep(duration, 1, 0, False)
      self.assertEqual((r.runs, r.during, r.matched, r.late), (3, duration, duration, 0))
      self.assertEqual((r.reported_inactive, r.uncertain, r.after), (0, 0, 50))

  def test_lost_single_sample(self):
    r = sweep(1, 1, 0, True)
    self.assertEqual((r.runs_with_overlap, r.runs_no_detection, r.reported_inactive), (1, 1, 1))
    self.assertEqual((r.uncertain, r.matched, r.late), (0, 0, 0))

  def test_delayed_detection_can_be_entirely_outside_source_window(self):
    r = sweep(10, 1, 12, False)
    self.assertEqual((r.during, r.matched, r.late, r.runs_only_late), (10, 0, 10, 3))
    self.assertEqual(r.runs_no_detection, 0)

  def test_all_phases_and_age_limit(self):
    r = sweep(100, 10, 0, False)
    self.assertEqual((r.runs, r.during, r.after), (30, 1000, 500))
    # 10 samples for each camera phase, usable at ages 0..50 ms.
    # The last 6-tick window can extend past the source interval.
    self.assertEqual((r.matched + r.late, r.late), (600, 15))
    self.assertEqual(r.during, r.matched + r.uncertain + r.reported_inactive)
