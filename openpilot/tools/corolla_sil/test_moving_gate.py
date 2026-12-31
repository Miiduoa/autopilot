"""Pose, causality, timing and integration tests for the virtual-camera gate."""
import math
import unittest

import numpy as np

from openpilot.tools.corolla_sil.moving_gate import Selection, Virtual, compare, swept_depths
from openpilot.tools.corolla_sil.moving_projection import anticipate, predictions
from openpilot.tools.corolla_sil.moving_replay import evaluate, schedule, window
from openpilot.tools.corolla_sil.test_moving_projection import series, trajectory


class TestRelativeGate(unittest.TestCase):
  def test_same_path_matches_reference_including_missing_frames(self):
    motion = trajectory(20, dz=.75)
    data = series(2.3 - .14 * np.arange(17))
    data[:, 4] = 44. - .85 * data[:, 0]
    data = data[[0, 1, 2, 3, 4, 6, 9, 10, 12, 13, 14, 15, 16]]
    scene = window(15, 2, 19, np.empty((0, 11)), motion)
    old = schedule(2, scene.poses, data, anticipate(predictions(data, motion))[1], 3)
    depths = swept_depths(data, motion, 2, 19)
    selector = Selection(Virtual(depths, combine=False))
    self.assertTrue(any(old))
    for i in range(2 * len(depths) - 1):
      np.testing.assert_allclose(selector.at(i, i * .375), old[i // 2])

  def test_invariant_to_rotating_camera_and_nonzero_start(self):
    motion = trajectory(12, dz=.8)
    world = np.array([.4, 2., 20., 1.])
    rows = []
    for i, p in enumerate(motion.integrated):
      a, b = .02 * i, -.01 * i
      yaw = np.array([[math.cos(a), 0., math.sin(a)], [0., 1., 0.], [-math.sin(a), 0., math.cos(a)]])
      pitch = np.array([[1., 0., 0.], [0., math.cos(b), -math.sin(b)], [0., math.sin(b), math.cos(b)]])
      p[:3, :3] = yaw @ pitch
      rows.append([i, 1, *np.linalg.solve(p, world)[:3]])
    depth = np.linalg.solve(motion.integrated[3], world)[2]
    projected = swept_depths(np.array(rows), motion, 3, 11)
    self.assertEqual(projected[:2], ((), ()))
    np.testing.assert_allclose(projected[2:], np.full((7, 1), depth), atol=1e-9)

  def test_history_is_warm_but_earlier_observations_are_not_delivered(self):
    data = series([3., 2.8, 2.6, 2.4, 2.2, 2.])
    motion = trajectory(6)
    self.assertEqual(swept_depths(data, motion, 2, 4), ((), (), (10.,)))
    self.assertEqual(swept_depths(data[2:], motion, 2, 4), ((), (), ()))
    data[3:, 2:] = 50.
    motion.integrated[3:, 0, 3] = 90.
    self.assertEqual(swept_depths(data, motion, 2, 4), ((), (), (10.,)))

  def test_lateral_limit_and_initial_band_edge(self):
    motion = trajectory(6)
    self.assertEqual(swept_depths(series([7., 6., 5.46]), motion, 0, 4)[-1], ())
    self.assertEqual(swept_depths(series([7., 6., 5.44]), motion, 0, 4)[-1], (10.,))
    self.assertEqual(swept_depths(series([0., .8, 1.20]), motion, 0, 4)[-1], (10.,))
    self.assertEqual(swept_depths(series([-1.20]), motion, 0, 4)[2], (10.,))
    with self.assertRaises(ValueError):
      swept_depths(series([0.]), motion, 2, 6)

  def test_exact_camera_horizon_and_delayed_odd_tick(self):
    plan = Virtual(((), (2., 37., 37.1), ()), False)
    a, b = Selection(plan), Selection(plan)
    for tick in (0, 1):
      self.assertEqual(a.at(tick, 0.), ())
      self.assertEqual(b.at(tick, 0.), ())
    np.testing.assert_allclose(a.at(2, 2.), [35.2])
    np.testing.assert_allclose(a.at(3, 2.1), [35.2])
    np.testing.assert_allclose(b.at(2, 2.2), [35.2, 35.3])

  def test_three_extra_frames_and_replacement(self):
    depths = ((), (), (10.,), (20.,), (), (), (), ())
    replace, combine = (Selection(Virtual(depths, flag)) for flag in (False, True))
    for tick in range(15):
      baseline = replace.at(tick, 0.)
      union = combine.at(tick, 0.)
      expected = ([8.2] if 4 <= tick < 12 else []) + ([18.2] if 6 <= tick < 14 else [])
      np.testing.assert_allclose(union, expected)
      np.testing.assert_allclose(baseline, expected[-1:])

  def test_no_standstill_extension_while_moving_or_after_expiration(self):
    plan = Virtual(((), (), (11.,)) + ((),) * 13, False, stopped_hold=12)
    waiting = Selection(plan)
    travelling = Selection(plan)
    for tick in range(31):
      self.assertEqual(bool(waiting.at(tick, 0.)), 4 <= tick < 30)
      # Stopping only after normal expiry must not resurrect an old bound.
      self.assertEqual(bool(travelling.at(tick, min(.05 * tick, .6))), 4 <= tick < 12)
    with self.assertRaises(ValueError):
      Virtual(((),), True, stopped_hold=12)
    with self.assertRaises(ValueError):
      Virtual(((),), False, stopped_hold=2)

  def test_extension_needs_usable_line_and_is_cancelled_by_motion(self):
    depths = ((), (), (6.,)) + ((),) * 8
    past, resumes = (Selection(Virtual(depths, False, stopped_hold=12)) for _ in range(2))
    for tick in range(17):
      self.assertEqual(bool(past.at(tick, min(tick, 5))), 4 <= tick < 12)
      self.assertEqual(bool(resumes.at(tick, 0. if tick < 14 else .01)), 4 <= tick < 14)

  def test_errors_in_timing_and_horizon(self):
    for depths, hold in (((), 3), (((math.inf,),), 3), (((),), -1)):
      with self.assertRaises(ValueError):
        Virtual(depths, False, hold)
    with self.assertRaises(ValueError):
      Virtual(((), ()), False, reference=((),))
    with self.assertRaises(ValueError):
      Virtual(((),), False, 1.5)  # ty: ignore[invalid-argument-type]
    picker = Selection(Virtual(((),), True))
    for tick, x in ((1, 0.), (0, math.nan), (0, -.01)):
      with self.assertRaises(ValueError):
        picker.at(tick, x)
    self.assertEqual(picker.at(0, 0.), ())
    with self.assertRaises(ValueError):
      picker.at(0, 0.)

  def test_comparison_uses_nearest_ahead_and_stops_at_contact(self):
    plan = Virtual(((), (), (3.8, 6.8), (9.8,), (18.8,)), False, hold=0, reference=((), (), (5.,), (6.,), ()))
    poses = trajectory(5, dz=.9).integrated
    distance = np.arange(41) / 10.
    no_change = compare(plan, distance, poses, .299)
    self.assertIsNone(no_change["first_change_s"])
    partial = compare(plan, distance, poses, .31)
    self.assertAlmostEqual(partial["first_change_s"], .3)
    self.assertAlmostEqual(partial["forward_delta_m"], .30)
    self.assertEqual((partial["virtual_only"], partial["farther"]), (0, 1))
    full = compare(plan, distance, poses, .4)
    self.assertEqual((full["virtual_only"], full["farther"]), (1, 2))

  def test_reference_is_scoring_only_and_never_steers_the_replay(self):
    motion = trajectory(18)
    motion.speed[:] = 5.
    scene = window(15, 0, 17, np.empty((0, 11)), motion)
    lines = ((), ()) + ((8.,),) * 16
    result = evaluate(scene, Virtual(lines, True, reference=((),) * 18), "nominal")
    other = evaluate(scene, Virtual(lines, True, reference=((25.,),) * 18), "nominal")
    self.assertEqual(result["first_change_s"], .2)
    self.assertEqual(other["first_change_s"], 0.)
    for key in ("waiting_ticks", "peak_decel", "advanced_m", "alert_s", "contact", "restart_s", "end_s"):
      self.assertEqual(result[key], other[key])
