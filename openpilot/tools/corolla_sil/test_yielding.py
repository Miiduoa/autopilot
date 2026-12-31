from dataclasses import replace
import unittest

import numpy as np

from openpilot.common.hardware import PC
from openpilot.tools.corolla_sil.junction import LINE, TURN
from openpilot.tools.corolla_sil.yield_trials import control, first_contact, score
from openpilot.tools.corolla_sil.yielding import CAR, PERSON, Camera, CrossingGate, Motion, Reading, replay, scenes

SCENES = {s.name: s for s in scenes()}


class TestObservation(unittest.TestCase):
  def test_van_center_ray(self):
    for side in (-1, 1):
      for actor in (PERSON, CAR):
        motion = Motion(actor, 5., side)
        open_view, blocked = Camera(motion), Camera(motion, van=True)
        ms = round(1000 * (5. - 2. / actor.speed))
        self.assertIsNotNone(open_view.sample(ms, 10.))
        self.assertIsNone(blocked.sample(ms, 10.))
        self.assertIsNotNone(blocked.sample(5000, 10.))
        self.assertIsNotNone(blocked.sample(10000 - ms, 10.))
        self.assertIsNone(open_view.sample(5000, actor.station + 1.51))

  def test_camera_and_mask_are_at_capture(self):
    motion = Motion(PERSON, 5.)
    camera = Camera(motion, blackout=(3000, 4500), bias_y=.4)
    self.assertIsNone(camera.sample(3000, 15.))
    self.assertIsNone(camera.sample(4450, 15.))
    reading = camera.sample(4500, 15.)
    assert reading is not None
    self.assertAlmostEqual(reading.y, -.2)
    self.assertAlmostEqual(motion.y(4.5), -.6)
    self.assertAlmostEqual(reading.near, 37.2)
    with self.assertRaises(ValueError):
      Camera(motion, delay_ms=130)

  def test_paired_scenes(self):
    for first, second in (("empty", "miss"), ("pedestrian", "phantom"), ("pedestrian", "wrong_green_person"), ("vehicle", "wrong_green_car")):
      a, b = SCENES[first], SCENES[second]
      self.assertEqual(a.camera, b.camera)
      self.assertEqual(a.approach, b.approach)
      self.assertNotEqual((a.truth, a.signal), (b.truth, b.signal))


class TestGate(unittest.TestCase):
  @staticmethod
  def point(t, pos):
    return Reading(t, 37.2, pos, 1.2)

  def test_forecast_uses_only_observed_history(self):
    for sign in (-1, 1):
      guard = CrossingGate("predict")
      for i in range(2):
        self.assertIsNone(guard.update(self.point(i * 50, sign * (4. - .06 * i)), 10., 7.))
      self.assertEqual(guard.update(self.point(100, sign * 3.88), 10., 7.), 37.2)
      with self.assertRaises(ValueError):
        guard.update(self.point(300, 1.), 10., 7.)

  def test_passing_well_before_ego(self):
    guard = CrossingGate("predict")
    for i in range(3):
      self.assertIsNone(guard.update(self.point(i * 50, -2.5 + .06 * i), 0., 7.))

  def test_missing_and_changing_sides_delay_release(self):
    guard = CrossingGate("predict")
    self.assertEqual(guard.update(self.point(0, -1.2), 20., 5.), 37.2)
    self.assertEqual(guard.update(None, 20., 5.), 37.2)
    for i in range(2, 12):
      self.assertEqual(guard.update(self.point(i * 50, 2.), 20., 5.), 37.2)
    for i in range(12, 20):
      self.assertEqual(guard.update(self.point(i * 50, -2.), 20., 5.), 37.2)
    self.assertIsNone(guard.update(self.point(1000, -2.), 20., 5.))

  def test_direct_occupancy_has_no_memory(self):
    guard = CrossingGate("inside")
    self.assertIsNone(guard.update(self.point(0, -1.21), 0., 7.))
    self.assertEqual(guard.update(self.point(50, -1.2), 0., 7.), 37.2)
    self.assertIsNone(guard.update(None, 0., 7.))


class TestCollision(unittest.TestCase):
  def test_first_contact_before_or_after_ego_enters(self):
    for actor in (PERSON, CAR):
      begin, end = actor.bounds
      t = np.arange(22.)
      x = 8. * t
      # The near edge lies between two odometry samples.
      entry, leave = begin / 8., end / 8.
      for side in (-1, 1):
        def contact(when, t=t, x=x, actor=actor, side=side):
          return first_contact(t, x, Motion(actor, when + actor.half_time, side))
        self.assertEqual(contact(entry - .1), (entry, "front"))
        self.assertEqual(contact(entry)[1], "corner")
        self.assertEqual(contact(entry + .1)[1], "side")
        self.assertEqual(contact(entry - 2 * actor.half_time)[1], "corner")
        self.assertEqual(contact(leave)[1], "corner")
        self.assertEqual(contact(leave + 1e-5), (None, None))

  def test_stationary_side_touch_and_curb(self):
    t = np.arange(22.)
    x = np.minimum(t * 8., 40.)
    motion = Motion(PERSON, 10.)
    self.assertEqual(first_contact(t, x, motion), (9., "side"))
    self.assertEqual(first_contact(t, x, replace(motion, stop=1.5)), (None, None))
    self.assertEqual(first_contact(t, x, None), (None, None))

  def test_stopped_actor_remains_in_path(self):
    t = np.arange(22.)
    motion = Motion(PERSON, 4.)
    self.assertEqual(first_contact(t, t * 3., motion), (None, None))
    self.assertEqual(first_contact(t, t * 3., replace(motion, stop=0.))[1], "front")
    self.assertEqual(first_contact(t, t * 3., replace(motion, stop=1.199999))[1], "front")
    self.assertEqual(first_contact(t, t * 3., replace(motion, stop=1.2))[1], "corner")
    self.assertEqual(first_contact(t, t * 3., replace(motion, stop=1.200001)), (None, None))


@unittest.skipUnless(PC, "Desktop SIL only")
class TestYieldLoop(unittest.TestCase):
  def test_ignored_miss_and_first_impact(self):
    scene = SCENES["miss"]
    ref = control(scene.approach, "nominal")
    loop, r = replay(scene.approach, "nominal", scene.camera, "predict")
    for field in ("x", "v_true", "pcm_cmd", "a_target", "acc_sent"):
      np.testing.assert_array_equal(ref.cols[field], r.cols[field])
    row = score(scene, "nominal", r, ref, loop)
    self.assertIsNone(row["delivery_s"])
    self.assertIsNotNone(row["contact_s"])
    self.assertIsNone(row["terminal_stop"])
    self.assertIsNone(row["cleared_zone"])
    self.assertIsNone(score(SCENES["empty"], "nominal", r, ref, loop)["contact_s"])
    self.assertLess(row["crossing_s"], row["contact_s"])
    # A simulated stop after impact cannot convert it to a successful stop.
    r.cols["v_true"][r.t > row["contact_s"] + .1] = 0.
    self.assertEqual(row, score(scene, "nominal", r, ref, loop))

  def test_known_delay_and_same_sensor_counterfactual(self):
    scene = SCENES["pedestrian"]
    ref = control(scene.approach, "nominal")
    loop, r = replay(scene.approach, "nominal", scene.camera, "predict")
    self.assertEqual(loop.delivered, [ms + 150 for ms in loop.captures if ms + 150 < 20000])
    self.assertGreater(loop.yielding[0], loop.delivered[0])
    row = score(scene, "nominal", r, ref, loop)
    self.assertIsNone(row["contact_s"])
    self.assertLess(row["changed_s"], row["decel_s"])
    self.assertLess(row["decel_s"], row["stop_s"])
    self.assertGreater(row["first_stop_gap_m"], 0.)
    self.assertLess(row["restart_s"], row["crossing_s"])
    self.assertLess(LINE, TURN)
    self.assertTrue(row["cleared_zone"])
    phantom = score(SCENES["phantom"], "nominal", r, ref, loop)
    self.assertIsNone(phantom["actor"])
    self.assertEqual(row["stop_s"], phantom["stop_s"])
