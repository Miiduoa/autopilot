"""Synthetic timeline checks for retrospective extra-warning categories."""
import unittest

import numpy as np

from openpilot.tools.corolla_sil.kitti_band import Band
from openpilot.tools.corolla_sil.moving_extra import classify


def scene(n):
  center = np.zeros((n, 3), dtype=bool)
  band = Band(center, center.copy(), np.zeros(n, bool), np.zeros(n, bool), np.ones(n, bool), np.zeros(n, bool), center.copy())
  return np.zeros(n, bool), band, np.zeros(n, int)


class TestMovingExtra(unittest.TestCase):
  def test_exact_window_boundaries_and_partial_future(self):
    active, band, boxes = scene(50)
    band.people[[16, 49]] = True
    boxes[[16, 49]] = [2, 1]
    active[[0, 1, 16, 31, 32, 34, 48]] = True
    before = active.copy()
    result = classify(active, band, boxes)
    self.assertEqual((result["labels"], result["occupied"], result["active"], result["extra"]), (3, 2, 7, 6))
    # 1, 34 and 48 see a future entry. Frame 48 has only one later observation.
    self.assertEqual((result["part_future_15"], result["part_censored"], result["part_rest"]), (3, 0, 3))
    self.assertEqual(result["extra_recent_15"], 1)  # only frame 31
    np.testing.assert_array_equal(active, before)

  def test_right_edge_without_future_occupancy(self):
    active, band, boxes = scene(20)
    active[[4, 5, 19]] = True
    band.annotated[[4, 5]] = False
    result = classify(active, band, boxes)
    self.assertEqual((result["part_unannotated"], result["part_censored"], result["extra_unannotated"]), (1, 2, 2))
    self.assertEqual(result["part_future_15"], 0)

  def test_disjoint_priority_and_overlapping_context(self):
    active, band, boxes = scene(32)
    band.people[0] = True
    active[1:6] = True
    band.annotated[1] = False
    band.center[2, 1] = True
    band.extent[2:4, 2] = True
    band.expanded_x[2:5] = True
    boxes[[0, 2, 3, 4]] = [1, 2, 1, 1]
    result = classify(active, band, boxes)
    for part in ("unannotated", "other", "wider", "near", "rest"):
      self.assertEqual(result[f"part_{part}"], 1)
    self.assertEqual(sum(v for k, v in result.items() if k.startswith("part_")), result["extra"])
    self.assertEqual((result["extra_other"], result["extra_wider"], result["extra_near"], result["extra_outside"]), (1, 2, 3, 2))
    self.assertEqual((result["extra_recent_15"], result["extra_any_pedestrian"], result["extra_recent_and_pedestrian"]), (5, 3, 3))

  def test_reject_inconsistent_timelines(self):
    active, band, boxes = scene(2)
    for alerts, labels in ((active[:1], boxes), (active, boxes[:1]), (active.astype(int), boxes), (active, boxes - 1)):
      with self.assertRaises(ValueError):
        classify(alerts, band, labels)
    band.people[0] = True
    with self.assertRaises(ValueError):
      classify(active, band, boxes)
