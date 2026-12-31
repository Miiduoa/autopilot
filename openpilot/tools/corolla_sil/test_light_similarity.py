"""Synthetic border patterns for testing the offline group-exclusion diagnostic."""
from dataclasses import replace
import unittest

import numpy as np

from openpilot.tools.corolla_sil.light_color import COLORS, METHODS, OUTPUTS, classify, fit, observe
from openpilot.tools.corolla_sil.light_data import Crop
from openpilot.tools.corolla_sil.light_similarity import LIMITS, STRATA, borders, components, confusion, distances, evaluate


def crop(key: str, split: str, label: str, edge: int) -> Crop:
  rgb = np.zeros((24, 12, 3), np.uint8)
  rgb[:, :2] = rgb[:, -2:] = edge
  i = COLORS.index(label)
  rgb[i * 8:i * 8 + 8, 2:10] = ((240, 0, 0), (240, 240, 0), (0, 220, 140))[i]
  return Crop(key, split, label, rgb)


def examples() -> list[Crop]:
  # At 8 the path training(0)-training(8)-test(16)-test(24) has only one
  # cross-split edge. Neither member of the training pair may be retained.
  return [
    *(crop(f"z{i}", "training", c, 150) for i, c in enumerate(COLORS * 2)),
    crop("a", "training", "red", 0), crop("b", "training", "green", 8),
    crop("c", "test", "red", 16), crop("d", "test", "yellow", 24), crop("e", "test", "green", 70),
  ]


class TestLightSimilarity(unittest.TestCase):
  def test_strip_resampling_excludes_middle_even_for_odd_widths(self):
    image = np.full((13, 17, 3), 253, np.uint8)
    image[:, :2] = 4
    image[:, -2:] = (7, 8, 9)
    strips = borders(image)
    self.assertEqual(strips.shape, (288,))
    np.testing.assert_array_equal(strips[:144], np.full(144, 4))
    np.testing.assert_array_equal(strips[144:], np.tile([7, 8, 9], 48))
    for bad in (image[:, :5], image.astype(float), image[0], image[:0]):
      with self.assertRaises(ValueError):
        borders(bad)

  def test_exact_distance_and_transitive_components(self):
    points = np.array([[0, 255], [255, 0], [5, 0], [10, 0], [0, 0]], dtype=np.uint8)
    expected = [[sum((int(a) - int(b)) ** 2 for a, b in zip(x, y, strict=True)) for y in points] for x in points]
    squared = distances(points)
    np.testing.assert_array_equal(squared, expected)
    np.testing.assert_array_equal(components(squared <= 25), [0, 1, 2, 2, 2])
    with self.assertRaises(ValueError):
      components(np.array([[True, True], [False, True]]))
    with self.assertRaises(ValueError):
      distances(points.astype(float))

  def test_whole_group_excluded_matches_literal_refit(self):
    crops = examples()
    rows, totals = evaluate(crops)
    self.assertEqual([r["cross_edges"] for r in totals], [1, 3])
    self.assertEqual([(r["direct"], r["indirect"], r["separate"]) for r in totals], [(1, 1, 1), (2, 0, 1)])
    for total in totals:
      self.assertEqual((total["mixed_groups"], total["mixed_train"], total["mixed_test"], total["most_removed"]), (1, 2, 2, 2))
    for row in rows:
      sample = next(c for c in crops if c.key == row["key"])
      tensor = observe(sample.rgb, "standard")
      linked = sample.key in ("c", "d")
      self.assertEqual((row["group_train"], row["group_test"]), (2, 2) if linked else (0, 1))
      self.assertEqual(tuple(row["removed_" + c] for c in COLORS), (1, 0, 1) if linked else (0, 0, 0))
      if linked:
        self.assertEqual((row["nearest_key"], row["group_key"]), ("b", "a"))
      for arm, training in (("original", crops[:8]), ("excluded", crops[:6] if linked else crops[:8])):
        prediction = classify(fit(training), tensor)
        for k in (*METHODS, "votes"):
          self.assertEqual(row[arm + "_" + k], prediction[k])

  def test_test_labels_and_input_order_cannot_change_groups_or_decisions(self):
    crops = examples()
    rows, totals = evaluate(crops)
    changed = [replace(c, label="green") if c.split == "test" else c for c in reversed(crops)]
    self.assertEqual(evaluate(changed), ([{**r, "truth": "green"} for r in rows], totals))

  def test_confusions_partition_both_runs_and_include_empty_cells(self):
    rows, _ = evaluate(examples())
    table = confusion(rows)
    self.assertEqual(len(table), len(LIMITS) * (1 + len(STRATA)) * 2 * len(METHODS) * len(COLORS))
    self.assertTrue(any(r["n"] == 0 for r in table))
    for row in table:
      self.assertEqual(sum(row[k] for k in OUTPUTS), row["n"])
      if row["stratum"] == "all":
        self.assertEqual(row["n"], 1)
        strata = [r for r in table if r["stratum"] in STRATA and all(r[k] == row[k] for k in ("limit", "arm", "method", "truth"))]
        for k in OUTPUTS:
          self.assertEqual(sum(r[k] for r in strata), row[k])

  def test_reject_duplicate_keys_and_empty_retained_library(self):
    crops = examples()
    for bad in (crops + [crops[0]], crops[:8], crops[:6] + [crop("x", "test", "red", 150)]):
      with self.assertRaises(ValueError):
        evaluate(bad)
