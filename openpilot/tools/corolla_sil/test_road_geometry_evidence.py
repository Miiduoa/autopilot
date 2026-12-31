"""Audit published static KITTI Road geometry using only the CSVs and standard library."""
from collections import Counter
from itertools import product
import math
import unittest

from openpilot.tools.corolla_sil.test_kitti_tracking_evidence import read

KEYS = tuple(f"um_{i:06d}" for i in range(95))
MODES = ("straight", "aligned", "repeat6", "identity")
MODELS = ("aligned", "repeat6")
DEPTHS = ("12", "20", "30")
KINDS = ("lane", "road")
POINTS = 37 * 95
# Per-mask counts of placements with at least one known negative, in depth order.
OUTSIDE = {
  "straight": ((8, 23, 50), (5, 15, 38)), "aligned": ((8, 17, 37), (3, 12, 29)),
  "repeat6": ((4, 18, 44), (2, 13, 32)), "identity": ((9, 18, 38), (3, 11, 30)),
}


class TestRoadGeometryEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    fields = ("key", "mode", "z_m")
    cls.body = read("road_footprint", fields)
    cls.single = read("road_single", fields)
    cls.lines = read("lane_20m", ("key", "mode"))

  def test_complete_grids_and_twenty_meter_projection(self):
    self.assertEqual(set(self.body), set(product(KEYS, MODES, DEPTHS)))
    self.assertEqual(set(self.single), set(product(KEYS, MODELS, DEPTHS)))
    for (key, mode, z), r in self.body.items():
      self.assertEqual(r["crossed"], "False")
      x, heading = float(r["x_m"]), float(r["yaw_deg"])
      self.assertTrue(math.isfinite(x) and abs(heading) < 90.)
      if mode == "straight":
        self.assertEqual((x, heading), (0., 0.))
      if z == "20":
        lines = self.lines[key, mode]
        self.assertAlmostEqual(x, (float(lines["left_m"]) + float(lines["right_m"])) / 2., delta=1.01e-5)
        for kind in KINDS:
          if r[kind + "_mid"] == "inside":
            self.assertEqual(lines[kind + "_at_center"], "1")

  def test_point_counts_precedence_and_slices(self):
    for (key, mode, z), r in self.body.items():
      for kind in KINDS:
        outside, unknown = (int(r[f"{kind}_{state}_points"]) for state in ("outside", "unknown"))
        self.assertTrue(0 <= outside <= outside + unknown <= POINTS)
        expected = "outside" if outside else "unknown" if unknown else "inside"
        self.assertEqual(r[kind], expected, (key, mode, z, kind))
        slices = Counter(r[kind + "_" + part] for part in ("rear", "mid", "front"))
        self.assertLessEqual(set(slices), {"inside", "outside", "unknown"})
        self.assertLessEqual(slices["outside"], outside)
        self.assertLessEqual(slices["unknown"], unknown)
        self.assertLessEqual(slices["inside"] * 37, POINTS - outside - unknown)
        # Same photograph: at 20 m ignored points coexist with known negatives.
        # At 30 m no point has a label, for every placement and both masks.
        self.assertEqual(unknown > 0, key == "um_000010" and z in ("20", "30"))
        if unknown:
          self.assertEqual(unknown == POINTS, z == "30")
          self.assertEqual(outside > 0, z == "20")

  def test_footprint_denominators_and_missed_edges(self):
    for mode, counts in OUTSIDE.items():
      for kind, by_depth in zip(KINDS, counts, strict=True):
        for z, outside in zip(DEPTHS, by_depth, strict=True):
          unknown = int(z == "30")
          actual = Counter(self.body[k, mode, z][kind] for k in KEYS)
          self.assertEqual(actual, Counter(inside=95 - outside - unknown, outside=outside, unknown=unknown), (mode, z, kind))
    for z, missed in zip(DEPTHS, (3, 6, 10), strict=True):
      rows = [self.body[k, "aligned", z] for k in KEYS]
      self.assertEqual(sum(r["lane_mid"] == "inside" and r["lane"] == "outside" for r in rows), missed)
    rear = self.body["um_000000", "aligned", "12"]
    self.assertEqual([rear["lane_" + s] for s in ("rear", "mid", "front")], ["outside", "inside", "inside"])
    self.assertEqual((rear["lane_outside_points"], rear["road"]), ("22", "inside"))
    side = self.body["um_000004", "repeat6", "20"]
    self.assertTrue(all(side["lane_" + s] == "inside" for s in ("rear", "mid", "front")))
    self.assertEqual(side["lane_outside_points"], "4")
    discordant = self.body["um_000086", "aligned", "20"]
    self.assertEqual((discordant["lane"], discordant["road_outside_points"]), ("inside", "6"))

  def test_paired_footprints_at_fixed_depth(self):
    for before, after, expected in (("straight", "aligned", ((0, 0), (1, 7), (2, 15))),
                                    ("aligned", "repeat6", ((0, 4), (3, 2), (10, 3)))):
      for z, counts in zip(DEPTHS, expected, strict=True):
        pairs = Counter((self.body[k, before, z]["lane"], self.body[k, after, z]["lane"]) for k in KEYS)
        self.assertEqual((pairs["inside", "outside"], pairs["outside", "inside"]), counts)
        self.assertEqual(pairs["unknown", "unknown"], int(z == "30"))
    # A single known negative still counts. No minimum number of hits was imposed.
    self.assertEqual(self.body["um_000055", "straight", "20"]["lane"], "inside")
    self.assertEqual(self.body["um_000055", "aligned", "20"]["lane_outside_points"], "1")

  def test_support_abstention_and_shared_poses(self):
    for (key, mode, z), r in self.single.items():
      lines, original = self.lines[key, mode], self.body[key, mode, z]
      left, right = float(r["left_p"]), float(r["right_p"])
      self.assertTrue(0. <= left <= 1. and 0. <= right <= 1.)
      self.assertEqual(min(left, right), float(lines["p_min"]))
      self.assertEqual((left, right), tuple(float(self.single[key, mode, "20"][k]) for k in ("left_p", "right_p")))
      support = ("neither", "left", "right", "both")[int(left >= .5) + 2 * int(right >= .5)]
      self.assertEqual(r["support"], support)
      self.assertEqual(lines["prob_ok"], str(support == "both"))
      for kind in KINDS:
        self.assertEqual(r["strict_" + kind], original[kind] if support == "both" else "abstain")
        self.assertEqual(r["mean_" + kind], original[kind] if support != "neither" else "abstain")
        if support in ("both", "neither"):
          self.assertEqual(r["single_" + kind], r["mean_" + kind])
      for field in ("x_m", "yaw_deg"):
        self.assertEqual(r["mean_" + field], original[field] if support != "neither" else "")
        if support in ("both", "neither"):
          self.assertEqual(r["single_" + field], r["mean_" + field])
      if support in ("left", "right"):
        x = float(r["single_x_m"])
        self.assertTrue(math.isfinite(x) and abs(float(r["single_yaw_deg"])) < 90.)
        if z == "20":
          offset = 1.75 if support == "left" else -1.75
          self.assertAlmostEqual(x, float(lines[support + "_m"]) + offset, delta=1.01e-5)

  def test_policy_denominators_by_image_and_depth(self):
    support = {"aligned": Counter(both=21, left=3, right=1, neither=70), "repeat6": Counter(both=69, left=16, right=1, neither=9)}
    # Each policy has a pair of outside-count triples (lane, road). No unknown or crossed outputs survived the screen.
    expected = {
      "aligned": {"strict": ((0, 0, 8), (0, 0, 8)), "mean": ((0, 1, 9), (0, 1, 9)), "single": ((1, 2, 10), (1, 2, 10))},
      "repeat6": {"strict": ((0, 8, 28), (0, 7, 21)), "mean": ((0, 11, 38), (0, 9, 28)), "single": ((4, 17, 38), (4, 15, 31))},
    }
    for mode, policies in expected.items():
      for i, z in enumerate(DEPTHS):
        rows = [self.single[k, mode, z] for k in KEYS]
        self.assertEqual(Counter(r["support"] for r in rows), support[mode])
        for policy, counts in policies.items():
          abstain = 95 - support[mode]["both"] if policy == "strict" else support[mode]["neither"]
          for kind, by_depth in zip(KINDS, counts, strict=True):
            outside = by_depth[i]
            actual = Counter(r[policy + "_" + kind] for r in rows)
            self.assertEqual(actual, Counter(inside=95 - abstain - outside, outside=outside, abstain=abstain), (mode, z, policy, kind))

  def test_paired_regressions_and_improvements(self):
    # Single-side support only. At 30 m two lane improvements cancel two new failures in the total.
    for z, lane, road in zip(DEPTHS, ((4, 0), (7, 1), (2, 2)), ((4, 0), (6, 0), (3, 0)), strict=True):
      rows = [self.single[k, "repeat6", z] for k in KEYS if self.single[k, "repeat6", z]["support"] in ("left", "right")]
      self.assertEqual(len(rows), 17)
      for kind, expected in (("lane", lane), ("road", road)):
        pairs = Counter((r["mean_" + kind], r["single_" + kind]) for r in rows)
        self.assertEqual((pairs["inside", "outside"], pairs["outside", "inside"]), expected)
        r = self.single["um_000053", "aligned", z]
        self.assertEqual((r["mean_" + kind], r["single_" + kind]), ("inside", "outside"))
    r = self.single["um_000058", "repeat6", "30"]
    self.assertEqual((r["mean_lane"], r["single_lane"], r["mean_road"], r["single_road"]), ("outside", "inside", "inside", "outside"))
