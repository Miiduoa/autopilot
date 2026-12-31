import tempfile
import unittest
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil.pedestrian_eval import MODEL_SHA
from openpilot.tools.corolla_sil.video_detect import CLIPS
from openpilot.tools.corolla_sil.video_eval import POLICIES, associate, detections, score

CLIP = CLIPS["13"]
FRAME = np.array([[1., 0., 0., 10., 30., 1.]])
HIGH = np.array([[0., 0., 10., 30., .8]])
LOW = np.array([[0., 0., 10., 30., .25]])
EMPTY = np.empty((0, 5))


class TestFrameAlignment(unittest.TestCase):
  def test_cache_with_empty_frames(self):
    with tempfile.TemporaryDirectory() as d:
      path = Path(d)
      def save(data, **changes):
        np.savez(path / "13-full.npz", data=np.asarray(data), model=changes.get("model", MODEL_SHA),
                 clip=changes.get("clip", CLIP.digest), frames=changes.get("frames", CLIP.count), mode=changes.get("mode", "full"))
      rows = [[2, 0., 0., 1., 2., .7], [2, 1., 1., 2., 3., .5], [750, 0., 0., 1., 2., .25]]
      save(rows)
      frames = detections(path, "13", "full")
      self.assertEqual(len(frames), 750)
      self.assertEqual([frames[i].shape for i in (0, 1, 2, -1)], [(0, 5), (2, 5), (0, 5), (1, 5)])
      for k, value in (("mode", "small"), ("frames", 749), ("clip", "wrong"), ("model", "wrong")):
        save(rows, **{k: value})
        with self.assertRaises(ValueError):
          detections(path, "13", "full")
      for bad in (rows[::-1], [[0, 0., 0., 1., 2., .7]], [[3, 1., 1., 2., 3., np.nan]], [[3, 1., 1., 961., 3., .8]]):
        save(bad)
        with self.assertRaises(ValueError):
          detections(path, "13", "full")

  def test_confidence_order_half_iou_and_duplicate(self):
    boxes = np.array([[0., 0., 10., 30.], [0., 0., 5., 30.]])
    labels = FRAME[:, 1:5]
    self.assertEqual(associate(boxes, np.array([.2, .8]), np.array([1, 2]), labels).tolist(), [2])
    self.assertEqual(associate(boxes, np.array([.2, .8]), np.array([1, -1]), labels).tolist(), [1])
    self.assertEqual(associate(boxes, np.array([.2, .8]), np.array([1, 2]), np.zeros((0, 4))).size, 0)


class TestDiagnostics(unittest.TestCase):
  def test_gap_change_and_handoff_count_different_events(self):
    other = FRAME.copy()
    other[0, 0] = 2.
    truth = {1: FRAME, 2: FRAME, 3: FRAME, 4: other}
    observations = [HIGH, EMPTY, HIGH, HIGH]
    for method in POLICIES:
      row, _ = score(truth, observations, method, CLIP)
      self.assertEqual(row["matches"], 3)
      self.assertEqual(row["gaps"], 1)
      self.assertEqual(row["longest_internal_gap_s"], .04)
      self.assertEqual(row["track_changes"], int(method in ("greedy", "loose")))
      self.assertEqual(row["adjacent_changes"], 0)
      self.assertEqual(row["owner_changes"], 1)

  def test_visibility_and_low_scores(self):
    data = FRAME.copy()
    data[0, 5] = 0.
    truth = {1: data, 2: FRAME, 3: FRAME}
    observations = [LOW, HIGH, LOW]
    for method, expected in zip(POLICIES, (1, 1, 2, 3, 1), strict=True):
      row, _ = score(truth, observations, method, CLIP)
      self.assertEqual(row["matches"], expected)
      self.assertEqual(row["in_frame_vis90"], 2)
      self.assertEqual(row["in_frame_vis90_hits"], min(expected, 2))
      self.assertEqual(row["zero_visibility"], 1)
      self.assertEqual(row["zero_visibility_hits"], int(method == "loose"))
      self.assertEqual(row["small"], 3)

  def test_ordered_timeline_and_internal_gaps(self):
    truth = dict.fromkeys(range(1, 20), FRAME)
    obs = [EMPTY] * 19
    row, _ = score(truth, obs, "bridge", CLIP)
    self.assertEqual(row["never_matched"], 1)
    self.assertEqual(row["gaps"], 0)
    obs[1] = obs[15] = HIGH
    row, _ = score(truth, obs, "bridge", CLIP)
    self.assertEqual(row["gaps_ge_half_sec"], 1)
    self.assertEqual(row["longest_internal_gap_s"], .52)
    with self.assertRaises(ValueError):
      score({1: FRAME, 3: FRAME}, obs[:2], "bridge", CLIP)
    with self.assertRaises(ValueError):
      score({1: FRAME, 2: np.empty((0, 6)), 3: FRAME}, obs[:3], "bridge", CLIP)
