"""Synthetic 10 Hz pedestrian labels and 100 Hz ego samples. No controller runs."""
import unittest

import numpy as np

from openpilot.tools.corolla_sil.crowd_score import score
from openpilot.tools.corolla_sil.sim import Result


def trace(speed: float = 10.) -> Result:
  t = np.arange(101) * .01
  cols = {"x": t * speed, "v_true": np.full_like(t, speed), "a_true": np.zeros_like(t)}
  return Result(scenario="synthetic", t=t, cols=cols, sources=[], collided=False, collision_speed=0., min_gap=float("inf"), stop_gap=None,
                max_decel=0., max_jerk=0., blocked_tx=0, disengagements=[], fcw=False, can_invalid=0, safety_invalid=0)


def labels(*observations: tuple[int, int, float, float]) -> np.ndarray:
  rows = np.zeros((len(observations), 11))
  for row, point in zip(rows, observations, strict=True):
    row[[0, 1, 6, 8]] = point
  return rows


class TestCrowdScore(unittest.TestCase):
  def test_fractional_front_contact_caps_metrics(self):
    r = trace()
    r.cols["v_true"][54] = 6.
    r.cols["a_true"][53] = -2.
    gt = labels((5, 0, 0., 3.125), (6, 0, 0., 3.125))
    row = score(gt, r, 2.5)
    self.assertTrue(row["contact"])
    self.assertEqual((row["contact_id"], row["contact_ids"], row["contact_type"]), (0, "0", "front"))
    self.assertAlmostEqual(row["contact_s"], .5325)
    self.assertAlmostEqual(row["impact_kph"], 9. * 3.6)
    self.assertAlmostEqual(row["advanced_m"], 5.325)
    self.assertAlmostEqual(row["end_front"], 2.825)
    self.assertEqual(row["end_s"], row["contact_s"])
    self.assertEqual(row["peak_decel"], 2.)
    for key in ("terminal_stop", "stop_s", "stop_front_m", "restart_s"):
      self.assertIsNone(row[key])
    r.cols["v_true"][55:75] = 0.
    r.cols["a_true"][54:] = -8.
    r.cols["x"][55:] += 1.
    self.assertEqual(score(gt, r, 2.5), row)

  def test_tangent_between_ticks_and_just_outside(self):
    # At t=45.5 ms, Z reaches the front limit just as X leaves the side.
    # Neither surrounding 100 Hz sample has a contact.
    gt = labels((0, 7, .745, .755), (1, 7, 1.745, -.245))
    row = score(gt, trace(0.), 0.)
    self.assertAlmostEqual(row["contact_s"], .0455)
    self.assertEqual(row["contact_type"], "corner")
    self.assertEqual(row["impact_kph"], 0.)
    gt[:, 6] += .00001
    self.assertFalse(score(gt, trace(0.), 0.)["contact"])

  def test_lateral_offset_and_moving_person_at_rear(self):
    r = trace(0.)
    gt = labels((0, 8, 2.2, 1.), (1, 8, 1.3, 1.))
    self.assertFalse(score(gt, r, -4.)["contact"])
    row = score(gt, r, -4., lateral=.5)
    self.assertAlmostEqual(row["contact_s"], .05 / .9)
    self.assertEqual(row["contact_type"], "side")
    rear = score(labels((0, 8, 0., 2.57), (1, 8, 0., 3.57)), r, -8.)
    self.assertAlmostEqual(rear["contact_s"], .05)
    self.assertEqual(rear["contact_type"], "rear")

  def test_initial_overlap_last_frame_and_no_interpolation_across_missing_data(self):
    r = trace()
    row = score(labels((0, 2, 0., .2)), r, 0.)
    self.assertEqual((row["contact_s"], row["contact_type"], row["advanced_m"]), (0., "overlap", 0.))
    row = score(labels((10, 2, 0., 10.3)), r, 0.)
    self.assertEqual((row["contact_s"], row["contact_type"]), (1., "front"))
    for gt in (labels((2, 1, 0., 4.)), labels((2, 1, 0., 4.), (6, 1, 0., .1)),
               labels((5, 1, -2., 4.), (6, 2, 2., 4.)), labels((5, 1, -2., 4.), (7, 1, 2., 4.))):
      self.assertFalse(score(gt, r, 0.)["contact"])

  def test_simultaneous_ids_unordered_rows_and_later_contact(self):
    gt = labels((5, 12, 0., 5.6), (6, 3, 0., 5.6), (6, 12, 0., 5.6),
                (5, 3, 0., 5.6), (6, 1, 0., 6.), (5, 1, 0., 6.))
    row = score(gt, trace(), 0.)
    self.assertAlmostEqual(row["contact_s"], .53)
    self.assertEqual((row["contact_id"], row["contact_ids"]), (3, "3+12"))
    self.assertEqual(score(gt[::-1], trace(), 0.), row)

  def test_hard_braking_inside_person_interval(self):
    # Hit at 0.55 because the car comes to rest there. Interpolating between
    # only the 10 Hz ego endpoints would instead report 0.60.
    r = trace()
    r.cols["x"][55:] = 5.5
    r.cols["v_true"][55:] = 0.
    row = score(labels((5, 1, 1.2, 5.8), (6, 1, 1.2, 5.8)), r, 0.)
    self.assertAlmostEqual(row["contact_s"], .55)
    self.assertEqual(row["stop_s"], .55)
    self.assertEqual(row["contact_type"], "corner")
    self.assertAlmostEqual(row["impact_kph"], 0.)
    self.assertIsNone(row["terminal_stop"])

  def test_stop_restart_and_closed_half_second_window(self):
    r = trace(0.)
    r.cols["v_true"][10:21] = 5.
    r.cols["v_true"][31:50] = 5.
    r.cols["x"] = np.cumsum(r.cols["v_true"]) / 100.
    row = score(labels(), r, 1.)
    self.assertFalse(row["contact"])
    self.assertIsNone(row["contact_id"])
    self.assertIsNone(row["impact_kph"])
    self.assertEqual((row["stop_s"], row["stop_front_m"], row["restart_s"], row["restarts"]), (0., -1., .1, 2))
    self.assertTrue(row["terminal_stop"])
    self.assertAlmostEqual(row["advanced_m"], 1.5)
    r.cols["v_true"][50] = .01
    self.assertFalse(score(labels(), r, 1.)["terminal_stop"])

  def test_bad_inputs(self):
    r = trace()
    for gt in (labels((0, 0, 1., 2.), (0, 0, 2., 1.)), labels((11, 0, 0., 1.)), labels((1, 0, np.nan, 1.)), np.empty((0, 8))):
      with self.assertRaises(ValueError):
        score(gt, r, 0.)
    r.t[5] = .051
    with self.assertRaises(ValueError):
      score(labels(), r, 0.)
