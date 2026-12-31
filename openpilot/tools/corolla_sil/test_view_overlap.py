"""Check the synthetic sensor against the existing seven-sequence image evidence."""
from itertools import product
from types import SimpleNamespace
import unittest

import numpy as np

from openpilot.tools.corolla_sil import focus_coverage, view_overlap as vo
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


class TestOverlap(unittest.TestCase):
  def test_visible_duplicates_do_not_multiply_positives(self):
    seq = SimpleNamespace(frames=1, people=np.array([[0., 7., 0., 0., 30., 64.]]))
    frame = SimpleNamespace(boxes=np.array([[0., 0., 30., 64.], [0., 0., 30., 64.], [0., 0., 10., 45.]]))
    for size, miss in ((40, 2), (64, 1)):
      hits, count = vo.matched(seq, [frame], size)
      self.assertEqual(hits.tolist(), [True])
      self.assertEqual(count, miss)
    with self.assertRaises(ValueError):
      vo.matched(seq, [], 40)

  def test_partition_and_rgb_reproduction(self):
    data = read("view_overlap")
    old = {r["seq"]: r for r in read("focus_coverage") if r["mode"] == "prior"}
    self.assertEqual([(int(r["seq"]), int(r["pixels"]), r["group"]) for r in data],
                     list(product(focus_coverage.KEYS, (64, 40), vo.GROUPS)))
    for r in data:
      self.assertEqual(int(r["both"])+int(r["rgb_only"]), int(r["rgb"]))
      self.assertEqual(int(r["both"])+int(r["projection_only"]), int(r["projection"]))
      self.assertEqual(int(r["neither"])+int(r["rgb_only"])+int(r["projection"]), int(r["labels"]))
      if r["group"] == "all":
        prior = old[r["seq"]]
        self.assertEqual(r["labels"], prior["labels"])
        self.assertEqual(int(r["rgb"]), int(prior["observed"])+int(prior["new_observed"]))
        self.assertTrue(r["unmatched_projected"])
        sub = [s for s in data if s["group"] in ("clear", "occluded", "unknown") and
               s["seq"] == r["seq"] and s["pixels"] == r["pixels"]]
        for key in ("labels", "rgb", "projection", "both", "neither", "projection_only", "rgb_only"):
          self.assertEqual(sum(int(s[key]) for s in sub), int(r[key]))

  def test_entry_counts_and_misses_in_both_directions(self):
    data = read("view_overlap")
    for pixels, hits in (("64", (5749, 4466)), ("40", (6926, 4718))):
      for group, n, rgb in (("all", 10765, 6329), ("entry", 2999, 2188), ("moving_entry", 49, 19)):
        relevant = [r for r in data if r["pixels"] == pixels and r["group"] == group]
        self.assertEqual(sum(int(r["labels"]) for r in relevant), n)
        self.assertEqual(sum(int(r["rgb"]) for r in relevant), rgb)
        if group == "all":
          self.assertEqual(tuple(sum(int(r[k]) for r in relevant) for k in ("projection", "both")), hits)
          for mask in ("rgb_only", "projection_only"):
            self.assertGreater(sum(int(r[mask]) for r in relevant), 1000)
