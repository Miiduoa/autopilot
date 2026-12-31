"""Verify coordinate frames, observation order, receipt delays and dropout accounting."""
from dataclasses import replace
from types import SimpleNamespace
import unittest

import numpy as np

from openpilot.tools.corolla_sil import moving_replay, view_camera as vc, view_stream as vs, view_stress as stress
from openpilot.tools.corolla_sil.moving_gate import Virtual
from openpilot.tools.corolla_sil.test_view_camera import P2, PERSON


def world(n=9):
  poses = np.repeat(np.eye(4)[None], n, axis=0)
  poses[:, 2, 3] = np.arange(n)*.2
  scene = moving_replay.Window(15, 0, n-1, 2., poses, np.empty((0, 11)), np.empty((0, 11)))
  return vc.World(scene, [vc.actors([PERSON]) for _ in range(n)], vc.Camera(P2, 120, 80), P2)


def simulate(scene, profile, travel, delay=2):
  n = len(scene.actors)
  camera = vs.Stream(scene, profile, delay)
  gate = vs.LiveSelection(Virtual(((),)*n, False, stopped_hold=12, recheck=True), camera)
  log = []
  for i in range(2*n-1):
    x = float(travel[i*5])
    lines = gate.at(i, x)
    log.append(moving_replay.Decision(lines, next((v for v in lines if v > x), None), 0., False))
  result = SimpleNamespace(t=np.arange((n-1)*10+1)*.01, cols={"x": travel})
  plan = camera.audit(result, log)
  if plan != gate.plan:
    raise ValueError("Offline schedule does not match online receipts")
  return camera, log, plan


class TestViewStream(unittest.TestCase):
  def test_live_transform_with_nonzero_yaw(self):
    pose = np.array([[0., 0., 1., 3.], [0., 1., 0., .2], [-1., 0., 0., 7.], [0., 0., 0., 1.]])
    live, relative = vs.transform(pose, 5., True)
    self.assertEqual(live[2, 3], 5.)
    np.testing.assert_allclose(relative[:3, 3], [3., .2, 2.])
    np.testing.assert_allclose(live @ relative, pose)
    replay, identity = vs.transform(pose, 99., False)
    np.testing.assert_array_equal(replay, pose)
    np.testing.assert_array_equal(identity, np.eye(4))

  def test_identical_paths_produce_equal_views_and_reports(self):
    scene = world()
    x = np.arange(81)*.02
    a, b = [simulate(scene, vs.Profile(moving, 12), x) for moving in (False, True)]
    for f, g in zip(a[0].images, b[0].images, strict=True):
      np.testing.assert_array_equal(f.boxes, g.boxes)
    for r, s in zip(a[2].depths, b[2].depths, strict=True):
      np.testing.assert_allclose(r, s, rtol=0., atol=1e-9)

  def test_motion_changes_new_images_only(self):
    scene = world()
    travel = np.zeros(81)
    travel[21:] = np.arange(1, 61)*.1
    profile = vs.Profile(True, 23)
    moving, changed, _ = simulate(scene, profile, travel)
    fixed, recorded, _ = simulate(scene, replace(profile, moving=False), travel)
    self.assertFalse(any(len(f.boxes) for f in fixed.images))
    first = next(i for i, f in enumerate(moving.images) if len(f.boxes))
    self.assertGreater(first, 2)
    self.assertEqual(next(i for i, d in enumerate(changed) if d.line is not None), 2*(first+2))
    self.assertEqual(changed[:2*(first+2)], recorded[:2*(first+2)])

  def test_deliveries_use_capture_position_and_expire_outside_the_window(self):
    scene = world()
    for delay in (2, 3, 5):
      stream, log, plan = simulate(scene, vs.Profile(True, 12), np.arange(81)*.05, delay)
      self.assertEqual(plan.depths[:delay], ((),)*delay)
      self.assertEqual(plan.depths[delay:], tuple(stream.reports[:-delay]))
      self.assertEqual(next(i for i, d in enumerate(log) if d.line), 2*delay)
      self.assertAlmostEqual(log[2*delay].line, 100.*1.70/20.-1.8)

  def test_drop_three_distinguishes_visible_pixels_from_tracker_input(self):
    scene = world()
    base, _, _ = simulate(scene, vs.Profile(True, 12), np.zeros(81))
    missing, log, _ = simulate(scene, vs.Profile(True, 12, missing=(0, 1, 2)), np.zeros(81))
    self.assertEqual(next(i for i, d in enumerate(log) if d.line), 10)
    self.assertTrue(all(len(f.boxes) == 1 for f in missing.images))
    self.assertEqual(stress.inputs(base, missing, 4, 9), {"common_frames": 4, "tracker_boxes": 6,
                                                         "tracker_different": 3, "tracker_first_s": 0.})
    self.assertEqual(stress.inputs(base, missing, 1, 1)["tracker_different"], 1)

  def test_future_scene_does_not_change_earlier_receipts(self):
    scene = world()
    other = replace(scene, actors=scene.actors[:4]+[vc.actors([])]*5)
    a, b = [simulate(s, vs.Profile(True, 12), np.zeros(81)) for s in (scene, other)]
    self.assertEqual(a[2].depths[:6], b[2].depths[:6])
    self.assertNotEqual(a[2].depths[6:], b[2].depths[6:])
    self.assertEqual(a[1][:12], b[1][:12])

  def test_empty_timeline_and_invalid_inputs(self):
    scene = world()
    _, log, _ = simulate(replace(scene, actors=[vc.actors([])]*9), vs.Profile(True, 12), np.zeros(81))
    self.assertFalse(any(d.line for d in log))
    with self.assertRaises(ValueError):
      vs.Stream(scene, vs.Profile(True, 12), 0)
    stream = vs.Stream(scene, vs.Profile(True, 12), 2)
    for frame, d in ((1, 0.), (0, -1.), (0, np.inf)):
      with self.assertRaises(ValueError):
        stream.capture(frame, d)
    for args in ((False, 0, .5), (True, 40, -.01), (True, 64, np.nan)):
      with self.assertRaises(ValueError):
        vs.Profile(*args)
