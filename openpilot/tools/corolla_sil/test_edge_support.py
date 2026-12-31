"""Check the hypothetical height calculation against full per-box reprojection and fitting."""
import unittest

import numpy as np

from openpilot.tools.corolla_sil import crossing_forecast as cf, edge_support as es, moving_projection as mp
from openpilot.tools.corolla_sil.test_moving_projection import trajectory

P2 = np.array([[720., 0., 600., 44.], [0., 720., 180., -6.], [0., 0., 1., .02]])


def observation(i, top=160., u=360., bottom=245.):
  return np.array([[i, u-25., top, u+25., bottom, .9]])


def explicit(rows, pose, start, delta):
  changed = [group.copy() for group in rows]
  changed[-1][0, 2] -= delta
  points = mp.points(P2, changed)
  pred = cf.forecast(points, pose, start)
  return bool(cf.crosses(pred.x, pred.vx, cf.EXTENDED)[-1] and cf.crosses(pred.x, pred.slope, cf.EXTENDED)[-1])


class TestEndpoint(unittest.TestCase):
  def test_rotating_camera_and_original_axis_agree_with_refit(self):
    rng = np.random.default_rng(17)
    compared, recovered = 0, 0
    for n in range(3, 7):
      motion = trajectory(n, dz=.45, dx=.03)
      for i, pose in enumerate(motion.integrated):
        c, s = np.cos(.008*i), np.sin(.008*i)
        pose[:3, :3] = [[c, 0., -s], [0., 1., 0.], [s, 0., c]]
      for _ in range(14):
        slope = rng.uniform(0., 11.)
        rows = [observation(1, top=160.+rng.uniform(-2., 2.), u=350.+i*slope) for i in range(n)]
        points = mp.points(P2, rows)
        for start in (None, 0, 1):
          result = es.predict(points, motion, P2, start)
          self.assertTrue(np.all(result.selected[result.base.selected]))
          self.assertFalse(np.any(result.taller & result.base.selected))
          self.assertFalse(np.any(result.shorter & result.base.selected))
          if not result.base.selected[-1]:
            compared += 1
            self.assertEqual(result.taller[-1], explicit(rows, motion, start, 2.))
            self.assertEqual(result.shorter[-1], explicit(rows, motion, start, -2.))
            recovered += int(result.selected[-1])
    self.assertGreater(compared, 20)
    self.assertGreater(recovered, 0)

  def test_mirrored_approach_and_distant_objects(self):
    pose = trajectory(3)
    p2 = P2.copy()
    p2[:, 3] = 0.
    for scale in (1., -1.):
      data = [observation(1, u=600.+scale*(180.-i*2.5)) for i in range(3)]
      points = mp.points(p2, data)
      before = points.copy()
      result = es.predict(points, pose, p2)
      self.assertFalse(result.base.selected[-1])
      self.assertTrue(result.taller[-1])
      self.assertFalse(result.shorter[-1])
      np.testing.assert_array_equal(points, before)
      far = mp.points(p2, [observation(1, top=190., u=600.+scale*(180.-i*2.5)) for i in range(3)])
      other = es.predict(far, pose, p2)
      self.assertGreater(far[-1, 4], 20.)
      np.testing.assert_array_equal(other.selected, other.base.selected)

  def test_top_clip_and_gaps(self):
    pose = trajectory(4)
    box = observation(1, top=0., bottom=85.)
    rows = [box, box, box.copy(), box]
    points = mp.points(P2, rows)
    result = es.predict(points, pose, P2)
    self.assertFalse(result.taller.any())
    for seq in (rows[:1], [rows[0], rows[1], np.empty((0, 6)), rows[3]],
                [rows[0], rows[1], observation(2)]):
      cut = es.predict(mp.points(P2, seq), pose, P2)
      self.assertFalse((cut.taller | cut.shorter).any())
    empty = es.predict(np.empty((0, 5)), pose, P2)
    self.assertEqual(empty.selected.size, 0)

  def test_causality_and_no_cross_track_influence(self):
    rows = [observation(1, u=300.+i*6.) for i in range(8)]
    prefix = es.predict(mp.points(P2, rows[:6]), trajectory(6), P2, 0)
    rows[6][0, 1:5] += 30.
    combined = [np.vstack([a, observation(9, u=600.-i*20.)]) for i, a in enumerate(rows)]
    pose = trajectory(8, gps_dx=15.)
    pose.integrated[6:, 0, 3] = 200.
    changed = es.predict(mp.points(P2, combined), pose, P2, 0)
    for field in ("selected", "taller", "shorter"):
      np.testing.assert_array_equal(getattr(prefix, field), getattr(changed, field)[:12:2])

  def test_reject_invalid_histories_or_camera(self):
    for values in (np.zeros(3), np.ones((1, 2)), np.ones((1, 7)), np.full((1, 4), np.nan)):
      with self.assertRaises(ValueError):
        es.candidates(values, np.zeros(1), np.full(1, 10.), 2.)
    for height in (-1., 2., np.inf):
      with self.assertRaises(ValueError):
        es.candidates(np.zeros((1, 3)), np.zeros(1), np.array([height]), -2.)
    for row, col in ((1, 1), (2, 2)):
      p = P2.copy()
      p[row, col] *= -1.
      with self.assertRaises(ValueError):
        es.predict(mp.points(P2, [observation(1)]), trajectory(1), p)
