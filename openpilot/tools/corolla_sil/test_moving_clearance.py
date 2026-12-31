"""Independent analytic clearances with a 100 Hz bumper and 10 Hz observations."""
from itertools import product
import math
import unittest

import numpy as np

from openpilot.tools.corolla_sil.moving_clearance import closest


def labels(*values: tuple[int, int, float, float]) -> np.ndarray:
  result = np.zeros((len(values), 11))
  for row, value in zip(result, values, strict=True):
    row[[0, 1, 6, 8]] = value
  return result


class TestMovingClearance(unittest.TestCase):
  def check(self, gt, front, distance, time, actor):
    result = closest(gt, front)
    assert result is not None
    self.assertAlmostEqual(result[0], distance, places=10)
    self.assertAlmostEqual(result[1], time, places=10)
    self.assertEqual(result[2], actor)
    self.assertIs(type(result[2]), int)

  def test_four_corners_between_ticks_and_exact_tangency(self):
    front = 3. + np.arange(11) * .02
    for side, end, margin in product((-1, 1), (-1, 1), (0., .00001, .25)):
      # In local outward coordinates the offsets from a corner are
      # (margin + u, margin - u). u crosses zero at 45.5 ms.
      def observation(frame, side=side, end=end, margin=margin):
        u = frame - .455
        x = side * (1.2 + margin + u)
        z = front[frame * 10] + (.3 if end == 1 else -4.93) + end * (margin - u)
        return frame, 8, x, z

      with self.subTest(side=side, end=end, margin=margin):
        self.check(labels(observation(0), observation(1)), front, math.sqrt(2.) * margin, .0455, 8)

  def test_parallel_plateau_starts_between_ticks(self):
    gt = labels((0, 5, -1.655, 1.1), (1, 5, -.655, 1.1))
    self.check(gt, np.zeros(11), .8, .0455, 5)
    gt = labels((0, 5, 1.9, .65), (1, 5, 1.9, .65))
    self.check(gt, np.arange(11) / 10., .7, .035, 5)

  def test_individual_bumper_ticks_and_stationary_intervals(self):
    # The car reaches its final position at 40 ms. Endpoint-only interpolation
    # across the whole label interval would put the minimum at 100 ms.
    front = np.minimum(np.arange(11) * .1, .4)
    gt = labels((0, 1, 0., 1.7), (1, 1, 0., 1.7))
    self.check(gt, front, 1., .04, 1)
    self.check(gt, np.zeros(11), 1.4, 0., 1)
    self.check(labels((0, 0, -1.5, -5.33)), np.zeros(1), .5, 0., 0)

  def test_crossing_between_ticks_and_initial_overlap(self):
    # The whole car passes through an interior point in one tick. Neither a
    # segment endpoint nor a corner projection alone could establish contact.
    front = np.r_[-10., np.full(10, 10.)]
    gt = labels((0, 17, 0., 0.), (1, 17, 0., 0.))
    self.check(gt, front, 0., .00485, 17)
    self.check(labels((0, 4, 1., -1.)), np.zeros(1), 0., 0., 4)
    self.check(labels((1, 3, -1.2, -4.93)), np.zeros(11), 0., .1, 3)

  def test_isolated_points_and_no_interpolation_between_people_or_across_gaps(self):
    front = np.zeros(21)
    for later, identity in ((1, 2), (2, 1)):
      self.check(labels((0, 1, -3., 0.), (later, identity, 2., 0.)), front, .8, later * .1, identity)
    self.check(labels((0, 7, 0., 1.)), np.arange(11) * .1, .7, 0., 7)
    self.assertIsNone(closest(labels(), front))

  def test_tie_breaking_uses_time_then_id_even_with_unsorted_labels(self):
    for x, gap in ((1.8, .6), (0., 0.)):
      gt = labels((1, 12, -x, 0.), (2, 1, x, 0.), (1, 3, x, 0.), (0, 5, 2., 1.))
      self.check(gt, np.zeros(21), gap, .1, 3)
      self.check(gt[::-1], np.zeros(21), gap, .1, 3)
    self.check(labels((0, 1, 2., 0.), (1, 2, 1.9, 0.)), np.zeros(11), .7, .1, 2)

  def test_reject_invalid_traces(self):
    for front in (np.empty(0), np.zeros((11, 1)), np.array([np.inf]), np.array([np.nan])):
      with self.assertRaises(ValueError):
        closest(labels(), front)
    for gt in (np.empty((0, 8)), np.zeros(11), labels((0, 1, 0., 1.), (0, 1, 2., 2.)), labels((2, 1, 0., 1.)),
               labels((-1, 2, 0., 1.)), labels((1, -1, 1., 2.)), labels((1, 8, np.nan, 0.)), labels((0, 5, 0., np.inf))):
      with self.assertRaises(ValueError):
        closest(gt, np.zeros(11))
    for column in (0, 1):
      bad = labels((0, 0, 1., 2.))
      bad[0, column] = .5
      with self.assertRaises(ValueError):
        closest(bad, np.zeros(11))
