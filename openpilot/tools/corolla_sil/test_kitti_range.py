"""Synthetic projection and evaluation invariants, no KITTI data required."""
import unittest

import numpy as np

from openpilot.tools.corolla_sil.kitti_labels import Sequence
from openpilot.tools.corolla_sil.kitti_range import MODELS, breakdown, diagnostics, fit_height, locate, match, seam, trace_stats, windows

P2 = np.array([[700., 0., 603., 44.], [0., 710., 177., -.3], [0., 0., 1., .025]])


def person(frame=0, identity=1, x=2., z=20., height=1.7):
  u, v, scale = P2 @ [x, 1.65, z, 1.]
  return [frame, identity, u / scale - 10., (v - 710 * height) / scale, u / scale + 10., v / scale, x, 1.65, z, 0., 0.]


class TestKittiRange(unittest.TestCase):
  def test_projection_includes_all_translation_terms(self):
    labels = np.array([person(x=-2., z=4.), person(x=0.), person(x=3., z=31.)])
    for model in MODELS:
      np.testing.assert_allclose(locate(P2, labels[:, 2:6], 1.7, model), labels[:, [6, 8]], atol=1e-12)
      self.assertEqual(locate(P2, np.empty((0, 4)), 1.7, model).shape, (0, 2))
    self.assertGreater(locate(P2, labels[:1, 2:6], 1.8, "fitted")[0, 1], 4.)

  def test_invalid_intersections_and_misses(self):
    boxes = np.array([[10., 10., 20., 177.], [10., 10., 20., 175.], [np.nan] * 4])
    road = locate(P2, boxes, 1.7, "ground")
    self.assertTrue(np.isnan(road).all())
    mixed = locate(P2, boxes, 1.7, "blend")
    np.testing.assert_allclose(mixed, locate(P2, boxes, 1.7, "fixed"), equal_nan=True)
    stats = diagnostics(np.array([person()] * 3), boxes, road)
    self.assertEqual((stats["labels"], stats["hits"], stats["located"], stats["z_mae"]), (3, 2, 0, None))

  def test_no_evaluation_leakage_and_balance(self):
    # One very long track, one separate track, another sequence with just one row.
    a = [person(frame=i, height=1.6) for i in range(100)] + [person(identity=2, height=1.8)]
    hidden = person(identity=3, height=5.)
    hidden[-1] = 1
    data = {0: Sequence(P2, 100, np.array([*a, hidden])), 1: Sequence(P2, 1, np.array([person(height=1.9)]))}
    self.assertAlmostEqual(fit_height(data), 1.8)
    for key in (13, 16, 17, 18, 19):
      data[key] = Sequence(P2, 1, np.array([person(height=9.)]))
    self.assertAlmostEqual(fit_height(data), 1.8)
    with self.assertRaises(ValueError):
      fit_height({16: data[16]})

  def test_matching_and_unlabeled_frame_counts(self):
    gt = np.array([person(), person(frame=1), person(frame=2)])
    seq = Sequence(P2, 4, gt)
    b = gt[0, 2:6]
    obs = np.array([[0, *b, .5], [0, *(b + 1.), .8], [1, *b, .7], [2, *b, .4], [3, *b, .7]])
    result = match(seq, (0, 2, 3), obs, .5)
    np.testing.assert_array_equal(result.gt[:, 0], [0, 2])
    np.testing.assert_array_equal(result.boxes[0], b + 1.)
    self.assertTrue(np.isnan(result.boxes[1]).all())
    self.assertEqual((result.outputs, result.empty_outputs, result.empty_frames), (3, 1, 1))

  def test_seam_and_distance_edges(self):
    gt = np.array([person(z=z) for z in (9., 10., 20., 40.)])
    gt[:, [2, 4]] = [[0, 30], [835, 1012], [856, 1012], [857, 1224]]
    np.testing.assert_array_equal(seam(17, gt), [False, True, True, False])
    g = breakdown(gt)
    np.testing.assert_array_equal(np.stack([g[k] for k in ("lt10", "10to20", "20to40", "ge40")]), np.eye(4))

  def test_window_includes_all_misses_and_no_future_information(self):
    gt = np.array([person(frame=i) for i in range(81)])
    xz = np.full((81, 2), np.nan)
    xz[80] = [10., 1.]
    traces = windows(16, "full", gt, xz)
    stats = trace_stats(traces)[0]
    self.assertEqual((stats["first_hit"], stats["longest_miss"], stats["hits"]), (None, 80, 0))
    xz[3] = [1.5, 24.]
    traces = windows(16, "full", gt, xz)
    np.testing.assert_allclose(traces["0016-01-full"][3], [1., 1.2, -.5])
    stats = trace_stats(traces)[0]
    self.assertEqual((stats["first_hit"], stats["longest_miss"], stats["hits"]), (3, 76, 1))
    self.assertFalse(windows(16, "full", gt[:79], xz[:79]))
    with self.assertRaises(ValueError):
      windows(16, "full", np.delete(gt, 20, axis=0), xz)
