"""Properties of the offline two-clock geometry, including observation boundaries."""
import unittest

import numpy as np

from openpilot.tools.corolla_sil import occupancy_time as ot


def people(rows):
  gt = np.zeros((len(rows), 11))
  gt[:, [0, 1, 6, 8]] = rows
  return gt


class TestWindows(unittest.TestCase):
  def test_forward_passage_and_sign(self):
    # A single label at 0.2 s, front at 20 m/s. Vehicle enters at .25 s and exits at .5115 s.
    gt = people([(2, 0, 0., 5.3)])
    front = np.arange(61)/5.
    spans, mask = ot.checked(gt, front)
    np.testing.assert_allclose(spans, [[.05, .30]])
    self.assertEqual(mask, "0000111")
    self.assertEqual(ot.first_at(gt, front, .05), (.25, 0, "front"))
    self.assertIsNone(ot.first_at(gt, front, .049999))
    # Moving the label later shifts both bounds toward negative lag.
    gt[:, 0] = 4
    np.testing.assert_allclose(ot.windows(gt, front), [[-.15, .1115]])

  def test_constant_longitudinal_position_crossing_both_ways(self):
    gt = people([(2, 7, -2.4, 0.), (3, 7, 2.4, 0.)])
    front = np.zeros(51)
    for sign in (1, -1):
      gt[:, 6] *= sign
      np.testing.assert_allclose(ot.windows(gt, front), [[-.275, .275]])
      t, pid, kind = ot.first_at(gt, front, .0035)
      self.assertAlmostEqual(t, .2285)
      self.assertEqual((pid, kind), (7, "side"))

  def test_reversals_and_multiple_isolated_tangencies(self):
    gt = people([(3, 1, 1.2, 5.3)])
    front = np.zeros(61)
    front[[0, 31, 60]] = 5.
    spans, mask = ot.checked(gt, front)
    np.testing.assert_allclose(spans, [[-.3, -.3], [.01, .01], [.3, .3]])
    self.assertEqual(mask, "1000001")
    self.assertIsNone(ot.first_at(gt, front, .011))
    self.assertEqual(ot.first_at(gt, front, .01), (.31, 1, "corner"))

  def test_no_interpolation_through_gaps_or_between_people(self):
    for frame, pid in ((2, 1), (1, 2)):
      gt = people([(0, 1, -2., 0.), (frame, pid, 2., 0.)])
      self.assertEqual(ot.checked(gt, np.zeros(21)), ([], "0000000"))
      self.assertIsNone(ot.first_at(gt, np.zeros(21), -.025))

  def test_both_clocks_cropped_and_single_tick(self):
    gt = people([(0, 3, 0., 0.)])
    self.assertEqual(ot.checked(gt, np.zeros(1)), ([(0., 0.)], "0001000"))
    self.assertEqual(ot.checked(np.empty((0, 9)), np.zeros(1)), ([], "0000000"))
    self.assertEqual(ot.first_at(gt, np.zeros(1), 0.), (0., 3, "overlap"))
    self.assertIsNone(ot.first_at(gt, np.zeros(1), .000001))
    np.testing.assert_allclose(ot.windows(gt, np.zeros(11)), [[0., .1]])
    gt[:, 0] = 1
    np.testing.assert_allclose(ot.windows(gt, np.zeros(11)), [[-.1, 0.]])

  def test_set_difference_measure_excludes_isolated_points(self):
    self.assertEqual(ot.excess([(-.3, .2), (.28, .28)], [(-.3, -.2), (-.1, 0.), (.05, .06), (.1, .25)]),
                     [(-.2, -.1), (0., .05), (.06, .1)])
    self.assertEqual(ot.excess([(-.2, .2)], [(-.3, .3)]), [])
    self.assertEqual(ot.excess([(-.2, -.1), (.1, .2)], []), [(-.2, -.1), (.1, .2)])

  def test_invalid_inputs(self):
    gt = people([(0, 1, 0., 0.)])
    for other in (gt[:, :8], np.vstack([gt, gt]), gt+np.nan, gt+.1, gt-1, gt+2):
      with self.assertRaises(ValueError):
        ot.windows(other, np.zeros(11))
    for front in (np.zeros(0), np.zeros(12), np.zeros((1, 1)), np.array([np.inf])):
      with self.assertRaises(ValueError):
        ot.windows(gt, front)
    for lag in (.301, -.301, np.nan):
      with self.assertRaises(ValueError):
        ot.first_at(gt, np.zeros(11), lag)
    for shift in (1.1, -4, 4):
      with self.assertRaises(ValueError):
        ot.shifted(gt, np.zeros(11), shift)

  def test_randomized_piecewise_motion_and_timing(self):
    rng = np.random.default_rng(417)
    for _ in range(24):
      front = np.cumsum(rng.uniform(-.12, .42, 61))
      gt = people([(f, pid, rng.uniform(-3, 3), rng.uniform(-2, 10)) for f in range(7) for pid in (5, 2) if rng.random() > .25])
      rng.shuffle(gt)
      spans, _ = ot.checked(gt, front)
      for i in range(-3, 4):
        stamp, actors, kind = ot.shifted(gt, front, i)
        actual = ot.first_at(gt, front, i/10.)
        if stamp is None:
          self.assertIsNone(actual)
        else:
          self.assertAlmostEqual(actual[0], stamp)
          self.assertEqual(actual[1:], (actors[0], kind))
      for lag in [*rng.uniform(-.3, .3, 24), *(z for p in spans for z in p)]:
        self.assertEqual(ot.first_at(gt, front, lag) is not None, ot.includes(spans, lag))
