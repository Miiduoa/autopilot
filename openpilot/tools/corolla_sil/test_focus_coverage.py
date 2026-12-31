"""Association, denominator and regression checks for independent per-scale tracking."""
from itertools import product
from types import SimpleNamespace
import unittest

import numpy as np

from openpilot.tools.corolla_sil import edge_sources, focus_coverage as fc
from openpilot.tools.corolla_sil.test_edge_support import P2
from openpilot.tools.corolla_sil.test_focus_pair import observations
from openpilot.tools.corolla_sil.test_moving_projection import trajectory
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


class TestCoverage(unittest.TestCase):
  def test_duplicate_within_a_source_fails(self):
    stream = SimpleNamespace(frames=np.array([1, 1, 2, 2]))
    owners = np.array([5, 5, 6, -1])
    selected = np.ones(4, dtype=bool)
    with self.assertRaises(ValueError):
      fc.matches(stream, owners, selected)
    selected[0] = False
    self.assertEqual(fc.matches(stream, owners, selected), {(1, 5), (2, 6)})

  def test_unknown_is_not_negative_and_empty_stream_is_safe(self):
    raw = observations()
    people = np.zeros((8, 11))
    people[:, 0] = raw[:, 0]
    people[:, 1] = 7
    people[:, 2:6] = raw[:, 1:5]
    people[:, 6] = 4.
    people[:, 8] = 15.
    seq = SimpleNamespace(frames=8, people=people, p2=P2)
    counts, _ = fc.summarize(1, seq, trajectory(8), np.empty((0, 6)), raw)
    self.assertEqual([r["warnings"] for r in counts], [0, 8, 6])
    for r in counts:
      self.assertEqual(r["warnings"], r["short"])
      self.assertEqual((r["outside"], r["positive_frames"], r["unmatched"]), (0, 0, 0))

  def test_two_streams_cannot_claim_the_same_positive_twice(self):
    raw = observations()
    people = np.zeros((8, 11))
    people[:, 0] = raw[:, 0]
    people[:, 1] = 7
    people[:, 2:6] = raw[:, 1:5]
    people[:, 8] = 15.
    seq = SimpleNamespace(frames=8, people=people, p2=P2)
    counts, _ = fc.summarize(1, seq, trajectory(8), raw, raw.copy())
    for r in counts:
      self.assertEqual((r["warnings"], r["hit_frames"], r["present"]), (8, 8, 8))
      self.assertEqual((r["new_observed"], r["short"], r["repeat"]), (0, 0, 0))


class TestCoverageTables(unittest.TestCase):
  def test_seven_complete_sequences(self):
    data = read("focus_coverage")
    sizes = {4: 314, 13: 340, 14: 106, 15: 376, 16: 209, 17: 145, 19: 1059}
    self.assertEqual([(int(r["seq"]), r["mode"]) for r in data], list(product(fc.KEYS, fc.METHODS)))
    for r in data:
      self.assertEqual(int(r["frames"]), sizes[int(r["seq"])])
      self.assertEqual(int(r["warnings"]), sum(int(r[k]) for k in (*edge_sources.GROUPS, "repeat", "unmatched")))
      self.assertLessEqual(int(r["hit_frames"]), min(int(r["warned_frames"]), int(r["positive_frames"])))
      self.assertLessEqual(int(r["hit_frames"])+int(r["other_frames"]), int(r["warned_frames"]))
      self.assertLessEqual(int(r["observed"])+int(r["new_observed"]), int(r["labels"]))

  def test_no_loss_and_no_warning_without_track(self):
    rows = read("focus_groups")
    self.assertEqual([(int(r["seq"]), r["mode"], r["speed"], r["entry"]) for r in rows],
                     list(product(fc.KEYS, fc.METHODS, edge_sources.BUCKETS, edge_sources.GROUPS)))
    for r in rows:
      tracked = int(r["tracked_square"]) + int(r["extra_tracked"])
      self.assertLessEqual(int(r["warned"]), tracked)
      self.assertLessEqual(tracked, int(r["labels"]))
    for k, speed, entry in product(fc.KEYS, edge_sources.BUCKETS, edge_sources.GROUPS):
      x = [r for r in rows if (int(r["seq"]), r["speed"], r["entry"]) == (k, speed, entry)]
      self.assertEqual(len({(r["labels"], r["tracked_square"], r["extra_tracked"]) for r in x}), 1)
      prior, extra, confirmed = (int(r["warned"]) for r in x)
      self.assertLessEqual(prior, confirmed)
      self.assertLessEqual(confirmed, extra)

  def test_aggregate_and_reproduce_previous_sources(self):
    old = [r for r in read("edge_sources") if r["source"] == "square"]
    groups = read("focus_groups")
    for r in read("focus_coverage"):
      s = [g for g in groups if g["seq"] == r["seq"] and g["mode"] == r["mode"]]
      for k, name in (("labels", "labels"), ("tracked_square", "observed"), ("extra_tracked", "new_observed")):
        self.assertEqual(sum(int(g[k]) for g in s), int(r[name]))
      for entry in edge_sources.GROUPS:
        self.assertEqual(sum(int(g["warned"]) for g in s if g["entry"] == entry), int(r[entry]))
      if r["mode"] == "prior" and int(r["seq"]) in edge_sources.KEYS:
        compare = {(a["speed"], a["group"]): int(a["base"])+int(a["added"]) for a in old if a["seq"] == r["seq"]}
        self.assertEqual(sum(compare[b, "unmatched"] for b in edge_sources.BUCKETS), int(r["unmatched"]))
        for g in s:
          self.assertEqual(int(g["warned"]), compare[g["speed"], g["entry"]])
