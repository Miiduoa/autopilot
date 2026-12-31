import unittest

import numpy as np

from openpilot.tools.corolla_sil.video_tracker import METHODS, Tracker, iou_matrix


def boxes(*lefts: float) -> np.ndarray:
  return np.array([[x, 0., x + 10., 20.] for x in lefts], dtype=float).reshape(-1, 4)


def tick(tracker: Tracker, frame: int, *detections: tuple[float, float]) -> list[int]:
  ids = tracker.update(frame, boxes(*(x for x, _ in detections)), np.array([s for _, s in detections]))
  assert ids.shape == (len(detections),) and np.issubdtype(ids.dtype, np.signedinteger)
  assert len(np.unique(ids[ids > 0])) == np.count_nonzero(ids > 0)
  return ids.tolist()


class TestIoU(unittest.TestCase):
  def test_empty_inputs(self):
    for n, m in ((0, 0), (0, 3), (3, 0)):
      self.assertEqual(iou_matrix(boxes(*range(n)), boxes(*range(m))).shape, (n, m))
    self.assertEqual(iou_matrix(np.array([]), boxes(1.)).shape, (0, 1))

  def test_half_open_and_zero_area(self):
    a = np.array([[0, 0, 10, 10], [5, 5, 5, 5]])
    b = np.array([[0, 0, 10, 10], [10, 0, 20, 10], [5, 5, 15, 15], [5, 5, 5, 5]])
    expected = np.array([[1., 0., 1. / 7., 0.], [0., 0., 0., 0.]])
    np.testing.assert_allclose(iou_matrix(a, b), expected)
    np.testing.assert_allclose(iou_matrix(b, a), expected.T)


class TestVideoTracker(unittest.TestCase):
  def test_thresholds_and_low_cannot_seed_or_steal(self):
    for method in METHODS:
      tr = Tracker(method, 30.)
      self.assertEqual(tick(tr, 1, (20., .4999), (0., .50)), [-1, 1])
      # The lower score has better overlap but the high-scoring pass gets priority.
      self.assertEqual(tick(tr, 2, (0., .45), (1., .50), (20., .25)), [-1, 1, -1])
      self.assertEqual(tick(tr, 3, (2., .25), (20., .50)), [-1 if method == "greedy" else 1, 2])
      self.assertEqual(tick(tr, 4, (3., .24999)), [-1])
      self.assertEqual(tick(tr, 5, (4., .95)), [3 if method == "greedy" else 1])

  def test_exact_iou_cutoff(self):
    for method in METHODS:
      for width, expected in ((3., 1), (2.999, 2)):
        with self.subTest(method=method, width=width):
          tr = Tracker(method, 25.)
          self.assertEqual(tick(tr, 1, (0., .6)), [1])
          ids = tr.update(2, np.array([[0., 0., width, 20.]]), np.array([.6]))
          self.assertEqual(ids.tolist(), [expected])

  def test_order_and_one_to_one_ties(self):
    for method in METHODS:
      tr = Tracker(method, 30.)
      self.assertEqual(tick(tr, 1, (0., .8), (0., .8), (40., .5)), [1, 2, 3])
      self.assertEqual(tick(tr, 2, (40., .6), (0., .9), (0., .9), (0., .9)), [3, 1, 2, 4])
      expected = {"greedy": [-1, -1], "bridge": [1, 3], "guarded": [-1, 3]}
      self.assertEqual(tick(tr, 3, (0., .25), (40., .25)), expected[method])

  def test_empty_frames_expiration_and_velocity(self):
    # Up to two missed frames at 8 fps. The new box is disjoint from the last observation.
    for method in METHODS:
      tr = Tracker(method, 8.)
      self.assertEqual(tick(tr, 1, (0., .9)), [1])
      self.assertEqual(tick(tr, 2, (4., .9)), [1])
      for i in (3, 4):
        self.assertEqual(tick(tr, i), [])
      self.assertEqual(tick(tr, 5, (16., .9)), [2 if method == "greedy" else 1])
      for i in (6, 7, 8):
        self.assertEqual(tick(tr, i), [])
      self.assertEqual(tick(tr, 9, (16., .45)), [-1])
      self.assertEqual(tick(tr, 10, (16., .6)), [3 if method == "greedy" else 2])

  def test_exact_gap_limit_for_stationary_track(self):
    for method, fps, missing, expected in (("greedy", 30., 1, 2), ("bridge", 10., 2, 1), ("bridge", 10., 3, 2)):
      tr = Tracker(method, fps)
      self.assertEqual(tick(tr, 1, (1., .8)), [1])
      for frame in range(2, missing + 2):
        tick(tr, frame)
      self.assertEqual(tick(tr, missing + 2, (1., .8)), [expected])

  def test_motion_helps_at_crossing(self):
    for method in METHODS:
      tr = Tracker(method, 25.)
      tick(tr, 1, (0., .9), (12., .9))
      self.assertEqual(tick(tr, 2, (4., .9), (8., .9)), [1, 2])
      self.assertEqual(tick(tr, 3, (8., .9), (4., .9)), [2, 1] if method == "greedy" else [1, 2])

  def test_owned_history_and_no_aliasing(self):
    tr = Tracker("bridge", 30.)
    source = boxes(0.)
    first = tr.update(1, source, np.array([.7]))
    source[:] = boxes(100.)
    self.assertEqual(tick(tr, 2, (100., .7), (0., .7)), [2, 1])
    self.assertEqual(first.tolist(), [1])

  def test_invalid_inputs_do_not_advance(self):
    for method, fps in (("other", 30.), ("greedy", 0.), ("bridge", float("nan")), ("bridge", float("inf"))):
      with self.assertRaises(ValueError):
        Tracker(method, fps)
    tr = Tracker("bridge", 30.)
    for frame in (0, 2):
      with self.assertRaises(ValueError):
        tick(tr, frame)
    for coords, scores in ((boxes(0.), []), (boxes(0.), [np.inf]), (boxes(np.nan), [.9]), (np.zeros((1, 4)), [.9]),
                           (np.zeros((1, 3)), [.9]), (np.array([[5., 0., 4., 1.]]), [.9])):
      with self.assertRaises(ValueError):
        tr.update(1, coords, np.array(scores))
    self.assertEqual(tick(tr, 1, (0., .9)), [1])
    with self.assertRaises(ValueError):
      tick(tr, 1)
    self.assertEqual(tick(tr, 2, (0., .9)), [1])


class TestGuarded(unittest.TestCase):
  def test_weak_requires_two_high_hits_and_recent_high(self):
    tr = Tracker("guarded", 8.)
    self.assertEqual(tick(tr, 1, (0., .5)), [1])
    self.assertEqual(tick(tr, 2, (0., .49)), [-1])
    self.assertEqual(tick(tr, 3, (0., .5)), [1])
    self.assertEqual(tick(tr, 4, (0., .25)), [1])
    self.assertEqual(tick(tr, 5, (0., .25)), [1])  # exactly .25 s since last high
    self.assertEqual(tick(tr, 6, (0., .25)), [-1])
    self.assertEqual(tick(tr, 7, (0., .5)), [1])
    self.assertEqual(tick(tr, 8, (0., .25)), [1])

  def test_missed_frame_and_alternative_tracks(self):
    for width, rival, expected in ((5., 4., 1), (5., 4.001, 3), (4.999, 3., 3)):
      with self.subTest(width=width, rival=rival):
        tr = Tracker("guarded", 30.)
        tr.update(1, np.array([[0., 0., width, 20.], [0., 0., rival, 20.]]), np.ones(2))
        tick(tr, 2)
        # Following a gap, .50 IoU must beat the other track by at least .10.
        self.assertEqual(tick(tr, 3, (0., .5)), [expected])

  def test_alternative_boxes_across_both_score_tiers(self):
    for rival, confidence, expected in ((4., .25, 1), (4.001, .25, -1), (5., .2499, 1)):
      with self.subTest(rival=rival, confidence=confidence):
        tr = Tracker("guarded", 30.)
        tick(tr, 1, (0., .5))
        tick(tr, 2, (0., .5))
        candidates = np.array([[0., 0., 5., 20.], [0., 0., rival, 20.]])
        self.assertEqual(tr.update(3, candidates, np.array([.25, confidence])).tolist(), [expected, -1])

    tr = Tracker("guarded", 30.)
    tick(tr, 1, (0., .5))
    tick(tr, 2, (0., .5))
    tick(tr, 3)
    # Neither tier can safely claim this old ID. The high score still starts a new one.
    self.assertEqual(tick(tr, 4, (0., .9), (0., .25)), [2, -1])
