"""Scoring is testable without images, torch or a network connection."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from openpilot.tools.corolla_sil.pedestrian_eval import annotations, detect, match, tiles


class TestPedestrianEvaluation(unittest.TestCase):
  def test_crops_supplement_but_do_not_filter_full_frame(self):
    # The detector reports a 100 px person and a 99 px person in every window.
    response = {"boxes": np.array([[20, 30, 60, 130], [90, 15, 120, 114]]),
                "labels": np.array([1, 1]), "scores": np.array([.8, .6])}
    model = Mock(return_value=[response])
    torch = SimpleNamespace(tensor=np.array, cat=np.concatenate)
    nms = Mock(return_value=np.arange(6))
    vision = SimpleNamespace(ops=SimpleNamespace(nms=nms))
    boxes, scores = detect(model, np.zeros((3, 400, 400)), False, torch, vision, small_only=True)
    self.assertEqual(model.call_count, 5)
    np.testing.assert_array_equal(boxes[:, 3] - boxes[:, 1], [100, 99, 99, 99, 99, 99])
    np.testing.assert_array_equal(boxes[-1], [250, 175, 280, 274])
    np.testing.assert_array_equal(scores, [.8, .6, .6, .6, .6, .6])

  def test_overlapping_tiles(self):
    whole, *parts = tiles(201, 109)
    self.assertEqual(whole, (0, 0, 201, 109))
    self.assertEqual(len(parts), 4)
    cover = np.zeros((109, 201))
    for x, y, x1, y1 in parts:
      cover[y:y1, x:x1] += 1
    self.assertEqual(cover.min(), 1)
    self.assertEqual(cover[54, 100], 4)

  def test_one_based_coordinates(self):
    text = 'Objects with ground truth : 1\nBounding box for object 1 (Xmin, Ymin) - (Xmax, Ymax) : (1, 2) - (20, 101)'
    np.testing.assert_array_equal(annotations(text), [[0, 1, 20, 101]])
    with self.assertRaises(ValueError):
      annotations(text.replace("truth : 1", "truth : 2"))

  def test_duplicate_and_missing_predictions(self):
    truth = np.array([[0., 0., 20., 100.], [50., 0., 70., 80.]])
    boxes = truth[[0, 0, 1]]
    scores = np.array([.6, .9, .3])
    self.assertEqual(match(truth, boxes, scores, .5), (1, 1, 1, 1))
    self.assertEqual(match(truth, boxes, scores, .3), (2, 1, 1, 0))
    self.assertEqual(match(truth, boxes[:0], scores[:0], .5), (0, 0, 1, 1))

  def test_half_overlap_is_inclusive(self):
    truth = np.array([[0., 0., 20., 100.]])
    for width, hit in ((9., 0), (10., 1)):
      self.assertEqual(match(truth, np.array([[0., 0., width, 100.]]), np.array([1.]), .5)[0], hit)
