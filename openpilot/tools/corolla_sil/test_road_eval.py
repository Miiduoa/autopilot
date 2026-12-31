"""Synthetic checks of mask projection, interval scoring and confidence screens."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from openpilot.tools.corolla_sil import road_eval as re
from openpilot.tools.corolla_sil.road_model import MODEL_SHA


def observation():
  return re.Observation(np.repeat(np.array([[-5., -1.75, 1.75, 5., -4., 4.]]).T, 33, axis=1),
                        np.full((6, 33), .2), np.array([.1, .8, .9, .1]), np.array([0, 256]))


class TestRoadProjection(unittest.TestCase):
  def test_native_color_center_uses_translation(self):
    p2 = np.array([[800., 0., 600., 80.], [0., 800., 200., 0.], [0., 0., 1., 0.]])
    camera = np.eye(4)
    camera[:3, 3] = [.01, -1.5, .35]
    pixels, center = re.grid(p2, camera, np.array([-.09, .91]), np.array([10.35]))
    np.testing.assert_allclose(center, [-.09, .35])
    np.testing.assert_allclose(pixels, [[[600., 320.], [680., 320.]]])
    with self.assertRaises(ValueError):
      re.grid(p2, camera, z=np.array([.35]))

  def test_mask_outside_is_unknown_with_both_conventions(self):
    mask = np.array([[1, -1], [1, 0]], dtype=np.int8)
    uv = np.array([[[.49, 0.], [1., 0.], [1.1, .9], [2., 2.]]])
    np.testing.assert_equal(re.sample_mask(mask, uv, 0), [[1, -1, 0, -1]])
    np.testing.assert_equal(re.sample_mask(mask, uv, -1), [[-1, -1, 1, 0]])

  def test_camera_relative_lateral_and_forward_offsets(self):
    obs = observation()
    center = np.array([.4, .25])
    obs.lines[1:3] += np.array(re.ModelConstants.X_IDXS) * .1
    z = np.array([10.25, 20.25])
    np.testing.assert_allclose(re.intervals(obs, center, "lane", z), [[-.35, 3.15], [.65, 4.15]])
    np.testing.assert_allclose(re.intervals(obs, center, "road", z), [[-3.6, 4.4]] * 2)
    np.testing.assert_allclose(re.intervals(None, center, "lane", z), [[-1.75, 1.75]] * 2)
    with self.assertRaises(ValueError):
      re.intervals(obs, center, "road", np.array([0.]))

  def test_uncertain_spans_are_not_bridged(self):
    x = np.array([-2., -1., 0., 1., 2.])
    for bad in ([1, 1, 1, 0, 0], [0, 1, 1, 1, -1], [0, 1, 0, 1, 0], [0] * 5, [0, 1, -1, 1, 0]):
      self.assertIsNone(re.span(np.array(bad), x))
    self.assertEqual(re.span(np.array([0, 1, 1, 0, -1]), x), (-1.5, .5))


class TestRoadScoring(unittest.TestCase):
  def test_error_miss_and_lateral_bar_are_distinct(self):
    y = ((re.X >= -1.5) & (re.X <= 1.5)).astype(np.int8)
    a = re.score(y, np.array([-.75, 2.75]))
    self.assertEqual((a["error"], a["miss"], a["outside"]), (1., False, True))
    b = re.score(y, np.array([.5, 3.5]))
    self.assertTrue(b["miss"])
    c = re.score(y, np.array([1., -1.]))
    self.assertEqual((c["crossed"], c["tp"], c["fn"], c["error"]), (True, 0, 30, None))
    summary = re.summarize([a, b, c])
    self.assertEqual((summary["complete"], summary["scored_centers"], summary["bars_outside"]), (3, 2, 2))

  def test_unknowns_not_negative_or_true(self):
    y = np.array([-1, 0, 1, 0, 1, 0], dtype=np.int8)
    s = re.score(y, np.array([0., 2.]), np.arange(6))
    self.assertEqual(tuple(s[k] for k in ("tp", "fp", "fn", "tn", "ignored")), (1, 1, 1, 2, 1))
    self.assertIsNone(s["error"])
    self.assertAlmostEqual(re.summarize([s])["iou"], 1. / 3.)
    self.assertIsNone(re.summarize([])["iou"])

  def test_screen_uses_both_inner_lines_and_near_widths(self):
    obs = observation()
    center = np.zeros(2)
    bounds = re.intervals(obs, center, "lane")
    self.assertTrue(re.screen(obs, bounds, center)["combined"])
    bounds[-1] = [-3., 3.]
    self.assertTrue(re.screen(obs, bounds, center)["combined"])
    bounds[0] = [-1., 1.]
    self.assertFalse(re.screen(obs, bounds, center)["combined"])
    obs.probs[1] = .499
    self.assertFalse(re.screen(obs, bounds, center)["prob_ok"])
    obs.probs[1] = .5
    obs.stds[2] = .501
    self.assertFalse(re.screen(obs, re.intervals(obs, center, "lane"), center)["combined"])

  def test_cache_rejects_wrong_version_order_and_range(self):
    with TemporaryDirectory() as d, patch.object(re, "KEYS", ("uu_000000",)):
      path = Path(d) / "example.npz"
      data: dict = {"model": MODEL_SHA, "keys": ["uu_000000"] * 2, "modes": ["aligned", "repeat6"], "lines": np.zeros((2, 6, 33)),
              "stds": np.zeros((2, 6, 33)), "outside": np.zeros((2, 2)), "probs": np.zeros((2, 4))}
      np.savez(path, **data)
      self.assertEqual(list(re.read_cache(path)), ["uu_000000"])
      for change in ({"model": "other"}, {"modes": ["repeat6", "aligned"]}, {"lines": np.zeros((2, 6, 32))},
                     {"probs": np.full((2, 4), np.nan)}, {"outside": np.full((2, 2), -1)}):
        invalid: dict = {**data, **change}
        np.savez(path, **invalid)
        with self.assertRaises(ValueError):
          re.read_cache(path)
