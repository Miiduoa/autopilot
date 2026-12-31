"""Physical projection, crop, stereo checks and recorded evidence reconciliation."""
import unittest

import numpy as np

from openpilot.tools.corolla_sil import parallax_near as near, parallax_near_geometry as geom, parallax_near_consistency as consistency
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


class TestProjection(unittest.TestCase):
  def setUp(self):
    self.left = np.array([[710., 0., 600., 0.], [0., 710., 180., 0.], [0., 0., 1., 0.]])
    self.right = self.left.copy()
    self.right[0, 3] = -380.

  def test_cutoff_and_left_sampling(self):
    self.assertAlmostEqual(geom.nearest(self.left, self.right, .5), 380./142.)
    bottom = geom.boundary(self.left, 1.7)
    self.assertAlmostEqual(bottom, 710.*1.7/(368.5-180.))
    self.assertGreater(geom.boundary(self.left, 1.7, grade=.05), bottom)
    points = geom.plane(self.left, self.right)
    self.assertGreater(len(points), 0)
    self.assertTrue((points[:, 2] >= bottom-1e-10).all())
    pixels = geom.project(self.left, points)
    restored = (pixels-[96.5, 98.5])/2
    np.testing.assert_allclose(restored, np.rint(restored), atol=1e-9)
    self.assertLessEqual(int(np.rint(restored[:, 1].max())), 135)
    with self.assertRaises(ValueError):
      geom.nearest(self.right, self.left, 0.)
    with self.assertRaises(ValueError):
      geom.boundary(self.left, 1.7, bottom=180.)

  def test_shadows_both_cameras(self):
    rows = {row["case"]: row for row in geom.shadows(0, self.left, self.right)}
    self.assertGreater(rows["hidden"]["top_v"], 375)
    self.assertEqual(rows["hidden"]["either_block"], 0)
    self.assertGreater(rows["close"]["front_disp"], 142)
    self.assertGreater(rows["close"]["either_block"], rows["middle"]["either_block"])
    self.assertEqual(rows["side"]["left_block"], 0)
    self.assertGreater(rows["side"]["right_block"], 0)

  def test_intersections_use_finite_segments(self):
    points = np.array([[0., 0., 4.], [0., 0., .9], [0., 0., 1.], [2., 0., 4.], [2.1, 0., 4.]])
    low, high = np.array([-.5, -.5, 1.]), np.array([.5, .5, 2.])
    visible = geom.blocked(np.zeros(3), points, low, high)
    np.testing.assert_array_equal(visible, [True, False, True, True, False])
    self.assertFalse(geom.blocked(np.array([.6, 0., 0.]), np.array([[.6, 0., 3.]]), low, high).any())


class TestMeasurement(unittest.TestCase):
  def test_bin_edges_and_overlap(self):
    points = np.array([[-1.2, 1.35, 2.5], [1.2, 1.5, 3.], [0., 1.45, 8.], [0., 2.05, 6.], [-1., 0., 2.9], [1., .1, 7.9]])
    sparse = near.cells(*np.repeat(points, 7, axis=0).T)
    self.assertFalse(near.unpack(sparse["low"]).any())
    full = near.cells(*np.repeat(points, 8, axis=0).T)
    self.assertEqual(int(full["low"], 16), 1 << 65)
    self.assertEqual(int(full["high"], 16), (1 << 65)+1)
    self.assertTrue(near.unpack(full["high"])[-1, -1])
    self.assertEqual(full["low_m"], 2.5)
    with self.assertRaises(ValueError):
      near.unpack("f"*17)
    with self.assertRaises(ValueError):
      near.cells(np.array([0.]), np.array([1.]), np.array([-1.]))

  def test_mirrored_reverse_disparity(self):
    raw = np.full((1, 20), 112, dtype=np.int16)
    raw[0, 12:16] = [128, 128, 128, 128]
    other = np.full_like(raw, 112)
    other[0, 4:8] = [128, 144, 145, 112]
    v, u, keep = consistency.agree(raw, other)
    np.testing.assert_array_equal(keep, [True, True, False, False])
    np.testing.assert_array_equal(u, [12, 13, 14, 15])
    self.assertFalse(v.any())
    with self.assertRaises(ValueError):
      consistency.agree(raw, other[:, 1:])


class TestNearEvidence(unittest.TestCase):
  def test_geometry(self):
    specs = {r["seq"]: r for r in read("parallax_near_geometry")}
    self.assertEqual(len(specs), 9)
    for r in specs.values():
      self.assertGreater(float(r["disp_2p5"]), 142)
      self.assertLessEqual(float(r["z_best"]), float(r["z_center"]))
      self.assertLessEqual(float(r["z_center"]), float(r["z_worst"]))
      self.assertGreater(float(r["u_min"]), 240.5)
      self.assertLess(float(r["u_max"]), 1214.5)
      self.assertLess(float(r["raw_ground"]), max(float(r["ground_l"]), float(r["ground_r"])))
      self.assertLess(float(r["up_5"]), float(r["ground_l"]))
      self.assertGreater(float(r["down_5"]), float(r["ground_l"]))
    panels = read("parallax_near_panels")
    self.assertEqual(len(panels), 72)
    for p in panels:
      self.assertGreater(int(p["both"]), 0)
      self.assertLessEqual(int(p["searchable"]), int(p["both"]))
      self.assertEqual(p["surface"], str(int(float(p["min_band_area"]) >= .03)))
      if float(p["z"]) == 2.5:
        self.assertEqual(p["searchable"], "0")
      if float(p["z"]) <= 2.7:
        self.assertEqual(p["surface"], "0")
    shadows = read("parallax_near_shadows")
    self.assertEqual(len(shadows), 45)
    for r in shadows:
      self.assertLessEqual(int(r["either_block"]), int(r["rays"]))
      if r["case"] == "hidden":
        self.assertGreater(float(r["top_v"]), int(specs[r["seq"]]["height"]))
        self.assertEqual(int(r["either_block"]), 0)
        self.assertEqual(r["remaining_cells"], r["floor_cells"])

  def test_exposures_and_denominators(self):
    views = read("parallax_near_views")
    self.assertEqual(len(views), 990)
    self.assertEqual(len({(r["seq"], r["t"]) for r in views}), 990)
    patch = {r["seq"]: r["patch"] for r in read("parallax_clear_signals")}
    summary = read("parallax_near_summary")
    all_rows = {r["seq"]: r for r in summary if r["group"] == "all"}
    self.assertEqual(sum(int(r["slow"]) for r in all_rows.values()), 1016)
    self.assertEqual(sum(int(r["paired"]) for r in all_rows.values()), 990)
    masks = {}
    for k, row in all_rows.items():
      sub = [r for r in views if r["seq"] == k]
      self.assertEqual(len(sub), int(row["paired"]))
      for r in sub:
        t = int(r["t"])
        self.assertNotIn(t % 40, (20,))
        self.assertEqual(int(r["source"]), t-int(t % 40 > 20))
      low, high = (np.array([near.unpack(r[f]) for r in sub], bool).reshape(-1, 11, 6) for f in ("low", "high"))
      self.assertFalse(low[:, :5].any())
      self.assertEqual(low[:, 8:].all(axis=(1, 2)).sum(), int(row["visible"]))
      self.assertEqual(high.any(axis=(1, 2)).sum(), int(row["raised"]))
      self.assertEqual(sum(patch[k][int(r["t"])] == "1" for r in sub), int(row["patch"]))
      masks[k] = low, high
    depths = read("parallax_near_depth")
    self.assertEqual(len(depths), 9*11)
    for row in depths:
      low, high = masks[row["seq"]]
      j = int(2*float(row["z"])-5)
      self.assertEqual(int(row["low_cells"]), low[:, j].sum())
      self.assertEqual(int(row["raised_cells"]), high[:, j].sum())
      self.assertEqual(int(row["both_cells"]), (low[:, j] & high[:, j]).sum())
    people = read("parallax_near_people")
    self.assertEqual(len(people), 117)
    self.assertEqual([(r["seq"], r["t"], r["id"]) for r in people if r["alert"] == "0"], [("19", str(i), "83") for i in (1027, 1028, 1029)])

  def test_unobserved_pairs_and_counterexamples(self):
    rows = read("parallax_near_summary")
    self.assertEqual(len(rows), 9*4)
    for group, expected in (("all", (990, 934, 163, 0, 646)), ("patch", (163, 163, 163, 0, 134)),
                            ("empty", (526, 526, 158, 0, None)), ("person", (117, 63, 0, 0, 90))):
      subset = [r for r in rows if r["group"] == group]
      self.assertEqual(sum(int(r["missing_person"]) for r in subset), 1)
      for name, value in zip(("n", "visible", "reduced", "strict", "overlap"), expected, strict=True):
        if value is not None:
          self.assertEqual(sum(int(r[name]) for r in subset), value)
    actors = read("parallax_near_people")
    self.assertGreater(min(float(r["z"]) for r in actors), 4.)
    self.assertTrue(all(r["veto"] == "1" and r["patch"] == "0" for r in actors))
    runs = read("parallax_near_runs")
    self.assertTrue(all(r["rule"] == "patch" for r in runs))
    self.assertEqual(sum(int(r["end"])-int(r["start"])+1 for r in runs), 163)
    self.assertEqual(sum(int(r["empty"]) for r in runs), 158)

  def test_reverse_subset(self):
    accepted = {r["seq"]: r["patch"] for r in read("parallax_clear_signals")}
    expected = {(r["seq"], r["t"]): r for r in read("parallax_near_views") if accepted[r["seq"]][int(r["t"])] == "1"}
    self.assertEqual(len(expected), 163)
    for r in read("parallax_near_consistency"):
      ref = expected.pop((r["seq"], r["t"]))
      self.assertEqual(ref["source"], r["source"])
      self.assertEqual(int(ref["high"], 16).bit_count(), int(r["before"]))
      self.assertLessEqual(int(r["kept"]), int(r["pixels"]))
      self.assertLessEqual(int(r["edge"]), int(r["pixels"]))
      self.assertLessEqual(int(r["after"]), int(r["before"]))
      self.assertGreater(int(r["after"]), 0)
      self.assertEqual(r["visible"], "1")
    self.assertFalse(expected)


if __name__ == "__main__":
  unittest.main()
