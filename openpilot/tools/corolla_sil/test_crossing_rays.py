"""Projection, delivery and causal release checks without a vehicle."""
import unittest

import numpy as np

from openpilot.tools.corolla_sil import crossing_rays as r, crossing_rays_sil as study


class TestProbe(unittest.TestCase):
  def test_nearest_at_each_angle_and_parallel_edges(self):
    # The tangent to the edge is blocked even at zero horizontal gradient.
    u = np.array([0., .1, -.1, .09])
    v = np.full_like(u, .1)
    box = r.Box(0., 1., 5., 6., 1.6)
    second = r.Box(-1., 1., 8., 10., 1.6)
    for boxes in ((box, second), (second, box)):
      np.testing.assert_allclose(r.depth(boxes, 0., 0., u, v), [5., 5., 8., 5.])
    np.testing.assert_allclose(r.depth((box,), 0., 0., u, v), [5., 5., 17., 5.])
    np.testing.assert_allclose(r.depth((box,), 7., 0., u, v), [17.]*4)

  def test_ground_return_stops_at_top_of_box(self):
    ray = np.array([.15])
    z = r.depth([r.Box(-1., 1., 5., 9., .5)], 0., 0., ray*0., ray)
    np.testing.assert_allclose(z, [8.])

  def test_second_eye_occluded_cannot_claim_left_space(self):
    c = r.Camera()
    c.u = np.array([0.])
    c.v = np.array([.24])
    # The occluder is 2 m ahead of a camera that has already advanced 15 m.
    obstacle = r.Box(.14, .45, 17., 17.5, 1.6)
    self.assertEqual(c.observe((), 15.).local, 1)
    self.assertEqual(c.observe((obstacle,), 15.).local, 0)

  def test_disparity_bounds_and_near_sightline(self):
    c = r.Camera()
    flat = c.observe((), 15.30)
    self.assertEqual((flat.local, flat.wide, flat.low), (6, 12, 0))
    self.assertEqual(c.observe(r.world("down").frames[65], 15.30), flat)
    self.assertTrue(c.observe(r.world("kneel").frames[65], 15.30).warning)
    self.assertFalse(c.observe(r.world("stay").frames[65], 17.5).warning)
    self.assertEqual(c.observe(r.world("screen").frames[90], 15.30).local, 6)
    self.assertLess(c.observe(r.world("screen").frames[90], 15.30).wide, 12)

  def test_pose_changes_depth_even_at_fixed_time(self):
    c = r.Camera()
    boxes = r.world("stay").frames[1]
    self.assertGreater(c.observe(boxes, 15.).count, c.observe(boxes, 0.).count)
    self.assertEqual(c.observe(boxes, 21.), r.Evidence())

  def test_common_mode_corruption_never_changes_ground_truth(self):
    np.testing.assert_array_equal(r.world("stale").scene.gt, r.world("stay").scene.gt)
    self.assertTrue(r.world("stale").frames[54])
    self.assertFalse(r.world("stale").frames[55])
    self.assertFalse(r.world("stale").frames[84])
    self.assertTrue(r.world("stale").frames[85])
    self.assertTrue(r.world("false").frames[54])
    self.assertEqual(r.world("false").scene.gt.shape, (0, 11))

  def test_invalid_geometry(self):
    with self.assertRaises(ValueError):
      r.Camera(0)
    with self.assertRaises(ValueError):
      r.depth((), 0., 0., np.zeros(1), np.zeros(1))
    with self.assertRaises(ValueError):
      r.world("no")


class TestGate(unittest.TestCase):
  def test_three_observations_after_expiry(self):
    blocked, unknown = r.Evidence(3), r.Evidence()
    clear = r.Evidence(0, 6, 12, 6)
    inputs = [blocked]+[clear]*12+[unknown]+[clear]*3+[r.Evidence(0, 6, 11, 6, 5)]
    for rule in r.RULES+r.RECHECK:
      gate = r.Gate(rule)
      bits = [gate.receive(e) for e in inputs]
      self.assertEqual(bits.index(False), 11 if rule == "expire" else 16)
      self.assertEqual(bits[-1], rule in r.RECHECK)

  def test_invalidity_after_opening_differs_from_a_return(self):
    for rule in r.RECHECK:
      gate = r.Gate(rule)
      self.assertFalse(gate.receive(r.Evidence()))
      self.assertTrue(gate.receive(r.Evidence(3)))
      for _ in range(13):
        gate.receive(r.Evidence(0, 6, 12))
      self.assertFalse(gate.on)
      self.assertEqual(gate.receive(r.Evidence()), rule == "revoke")

  def test_delivery_and_no_future_peek(self):
    scene = r.world("missing")
    obs = study.Observer(scene, "missing", "local", 2)
    out = [obs.at(i, 0.) for i in range(12)]
    self.assertEqual(out, [()]*4+[(18.,)]*8)
    self.assertEqual(len(obs.frames), 6)
    with self.assertRaises(ValueError):
      obs.at(13, 0.)
    with self.assertRaises(ValueError):
      study.Observer(scene, "missing", "wide", 0)

  def test_independent_interval_check_with_multiple_withdrawals(self):
    rng = np.random.default_rng(370)
    values = [r.Evidence(4), r.Evidence(0, 6, 12, 6), r.Evidence(0, 6, 11, 5, 8), r.Evidence()]
    for _ in range(5):
      series = [values[i] for i in rng.choice(4, 200, p=(.05, .83, .08, .04))]
      for rule in r.RULES+r.RECHECK:
        gate = r.Gate(rule)
        applied = [gate.receive(v) for v in [r.Evidence()]*3+series[:-3]]
        np.testing.assert_array_equal(study.reconstruct(series, rule, 3), applied)
        np.testing.assert_array_equal(study.reconstruct(series[:100], rule, 3), applied[:100])


class TestTurnTime(unittest.TestCase):
  def test_only_delay_the_return_leg(self):
    from openpilot.tools.corolla_sil import crossing_rays_sweep as sweep
    original = sweep.scene(84)
    for turn in sweep.TURNS:
      moved = sweep.scene(turn)
      np.testing.assert_array_equal(moved.scene.gt[:85], original.scene.gt[:85])
      np.testing.assert_array_equal(moved.scene.gt[:, 0], np.arange(r.N))
      np.testing.assert_allclose(moved.scene.gt[84:turn+1, 6], 2.40)
      self.assertEqual(moved.frames[turn:], original.frames[84:84+r.N-turn])
      self.assertAlmostEqual(moved.scene.gt[turn+8, 6], 1.20)
      for i, entry in enumerate(moved.frames):
        self.assertAlmostEqual((entry[0].right+entry[0].left)*.5, moved.scene.gt[i, 6])
