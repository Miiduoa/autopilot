"""Artificial signal crops for tests. No image archive or vehicle required."""
from dataclasses import replace
import unittest

import numpy as np

from openpilot.tools.corolla_sil.light_color import COLORS, VIEWS, classify, evaluate, fit, observe, summary
from openpilot.tools.corolla_sil.light_data import Crop


def examples(split="training", copies=5):
  for i, color in enumerate(COLORS):
    pixels = np.zeros((24, 12, 3), np.uint8)
    pixels[8 * i:8 * i + 8, 2:10] = ((255, 0, 0), (255, 240, 0), (0, 220, 160))[i]
    for j in range(copies):
      yield Crop(f"{split}_{color}_{j}", split, color, pixels)


class TestLightColor(unittest.TestCase):
  def test_color_and_neighbors_on_vertical_lights(self):
    train = list(examples())
    library = fit(train)
    for crop in examples("test", 1):
      decision = classify(library, observe(crop.rgb, "standard"))
      self.assertEqual(decision["votes"], 5)
      for key in ("chroma", "neighbors", "agree"):
        self.assertEqual(decision[key], crop.label)

  def test_gray_and_missing_color(self):
    library = fit(list(examples()))
    red = next(examples()).rgb
    for view in ("gray", "upper_loss"):
      decision = classify(library, observe(red, view))
      self.assertEqual(decision["chroma"], "unknown")
      self.assertEqual(decision["agree"], "unknown")
    self.assertGreater(red[0, 5, 0], 0)
    with self.assertRaises(ValueError):
      observe(red, "training")

  def test_invalid_image_and_feature_domain(self):
    for image in (np.zeros((2, 4, 3)), np.zeros((2, 4), np.uint8), np.empty((0, 1, 3), np.uint8)):
      with self.assertRaises(ValueError):
        observe(image, "standard")
    for v in (-1., 256., np.inf):
      with self.assertRaises(ValueError):
        classify(fit(list(examples())), np.full((24, 12, 3), v))

  def test_test_labels_never_affect_predictions(self):
    train = list(examples())
    tests = list(examples("test", 1))
    with self.assertRaises(ValueError):
      fit(train + tests)
    with self.assertRaises(ValueError):
      evaluate(train + [replace(tests[0], key=train[0].key)])
    baseline = evaluate(train + tests)
    changed = evaluate(train[::-1] + [replace(c, label="green") for c in tests])
    self.assertEqual([{**row, "truth": "green"} for row in baseline], changed)
    self.assertEqual(len(baseline), 3 * len(VIEWS))
    self.assertTrue(all(r["n"] == 1 for r in summary(baseline)))

  def test_conflicting_color_and_class_are_unknown(self):
    train = [replace(c, label={"red": "green", "green": "red", "yellow": "yellow"}[c.label]) for c in examples()]
    decision = classify(fit(train), observe(next(examples()).rgb, "standard"))
    self.assertEqual((decision["chroma"], decision["neighbors"], decision["agree"]), ("red", "green", "unknown"))

  def test_close_vote_abstains_even_if_color_matches(self):
    train = list(examples())
    train[:2] = [replace(c, label="green") for c in train[:2]]
    decision = classify(fit(train), observe(next(examples()).rgb, "standard"))
    self.assertEqual((decision["chroma"], decision["neighbors"], decision["votes"], decision["agree"]), ("red", "red", 3, "unknown"))
