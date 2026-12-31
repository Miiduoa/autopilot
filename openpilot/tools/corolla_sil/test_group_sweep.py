import unittest

from openpilot.tools.corolla_sil.group_sweep import CASES, GAPS, released, visible_pair
from openpilot.tools.corolla_sil.group_trials import selected
from openpilot.tools.corolla_sil.yielding import FRAME


class TestSweep(unittest.TestCase):
  def test_match_closed_loop_inputs(self):
    opposite = CASES["swap_33"]
    parallel = CASES["parallel_swap"]
    late = next(s for s in selected(True) if s.name == "parallel_late")
    self.assertEqual(visible_pair(opposite.name, 33, 0, 450), opposite.cameras[::-1])
    self.assertEqual(visible_pair(parallel.name, 33, 0, 250), parallel.cameras)
    self.assertEqual(visible_pair(parallel.name, 33, 0, 600), late.cameras)
    self.assertEqual(parallel.truth, late.truth)

  def test_inter_detection_gaps(self):
    for name in CASES:
      for gap in GAPS:
        first, second = visible_pair(name, 0, 0, gap)
        last = first.blackout[0] - FRAME
        self.assertIsNotNone(first.sample(last, 33.))
        self.assertIsNone(first.sample(last + FRAME, 33.))
        self.assertIsNone(second.sample(last + gap - FRAME, 33.))
        self.assertIsNotNone(second.sample(last + gap, 33.))

  def test_opposite_and_parallel_failures(self):
    self.assertTrue(released("swap_33", 33, 0, 450, "tracks"))
    self.assertFalse(released("swap_33", 33, 0, 450, "projected"))
    self.assertTrue(released("parallel_swap", 33, 0, 600, "projected"))
    self.assertFalse(released("parallel_swap", 33, 0, 600, "tracks"))
