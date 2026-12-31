"""Recount the Road masks, fixed-distance comparisons and 20 m screens from the saved tables."""
from itertools import product
import unittest

from openpilot.tools.corolla_sil.road_data import KEYS
from openpilot.tools.corolla_sil.road_eval import MODES, Z
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


class TestRoadTables(unittest.TestCase):
  def test_masks_are_independent(self):
    rows = read("road_data")
    self.assertEqual(tuple(r["key"] for r in rows), KEYS)
    self.assertEqual(len({r["rgb_sha256"] for r in rows}), 289)
    for r in rows:
      self.assertFalse(r["duplicate_of"])
      self.assertEqual(bool(r["lane_positive"]), r["key"].startswith("um_"))
      for name in ("road", "lane") if r["lane_positive"] else ("road",):
        self.assertEqual(sum(int(r[name + k]) for k in ("_positive", "_background", "_ignore")), int(r["width"]) * int(r["height"]))
        self.assertLessEqual(int(r[name + "_ignored_blue"]), int(r[name + "_ignore"]))
    for column, count, pixels in (("road_ignored_blue", 21, 475), ("validity_mismatch", 6, 22566), ("lane_on_background", 86, 36177)):
      counts = [int(r[column]) for r in rows if r[column] and int(r[column])]
      self.assertEqual((len(counts), sum(counts)), (count, pixels))

  def test_reprojected_views(self):
    rows = read("road_views")
    self.assertEqual([(r["key"], r["mode"]) for r in rows],
                     [(k, m) for k in KEYS for m in (("aligned", "identity") if k.startswith("um_") else ("aligned",))])
    main = [r for r in rows if r["mode"] == "aligned"]
    self.assertTrue(all(int(r["narrow_clipped"]) == 0 for r in main))
    clipped = [100 * int(r["wide_clipped"]) / (512 * 256) for r in main]
    self.assertAlmostEqual(sum(clipped) / len(clipped), 15.898, places=3)

  def test_sections_and_ignored_points(self):
    rows = read("road_summary")
    expected = {}
    totals = ("tp", "fp", "fn", "tn", "ignored", "complete", "crossed", "scored_centers", "center_misses", "bars_outside", "narrow_truth")
    for group, images in (("um", 95), ("umm", 96), ("uu", 98)):
      for kind in ("lane", "road") if group == "um" else ("road",):
        for mode in ("straight", *(MODES if group == "um" else MODES[:2])):
          for offset in (0, -1):
            distances = (0, *Z) if not offset and mode in ("straight", "aligned", "repeat6", "identity") else (0,)
            for z in distances:
              expected[group, kind, mode, offset, int(z)] = images if z else images * len(Z)
    self.assertEqual(len(rows), len(expected))
    seen = {}
    for r in rows:
      key = r["group"], r["kind"], r["mode"], int(r["pixel_offset"]), int(r["z_m"])
      n = expected.pop(key)
      self.assertEqual(int(r["sections"]), n)
      self.assertEqual(sum(int(r[k]) for k in totals[:5]), n * 200)
      self.assertAlmostEqual(float(r["iou"]), int(r["tp"]) / sum(int(r[k]) for k in totals[:3]), delta=.0000051)
      self.assertEqual(int(r["scored_centers"]), int(r["complete"]))
      self.assertLessEqual(int(r["center_misses"]), int(r["bars_outside"]))
      self.assertLessEqual(int(r["bars_outside"]), int(r["scored_centers"]))
      seen[key] = r
    for (group, kind, mode, offset, z), row in seen.items():
      if z == 0 and (group, kind, mode, offset, 8) in seen:
        for column in totals:
          self.assertEqual(int(row[column]), sum(int(seen[group, kind, mode, offset, int(depth)][column]) for depth in Z))
    for mode, offset, count, misses, outside in (("straight", 0, 659, 39, 111), ("aligned", 0, 659, 30, 78),
                                                ("aligned", -1, 649, 33, 82), ("right", 0, 659, 37, 168)):
      result = seen["um", "lane", mode, offset, 0]
      self.assertEqual([int(result[c]) for c in ("complete", "center_misses", "bars_outside")], [count, misses, outside])

  def test_screens_count_rejected_good_estimates(self):
    cases = read("lane_20m")
    self.assertEqual([(r["key"], r["mode"]) for r in cases], list(product(KEYS[:95], ("straight", *MODES))))
    screens = read("lane_screen")
    self.assertEqual([(r["mode"], r["policy"]) for r in screens], list(product(MODES, ("all", "width_ok", "prob_ok", "combined"))))
    for s in screens:
      batch = [r for r in cases if r["mode"] == s["mode"]]
      kept = [r for r in batch if s["policy"] == "all" or r[s["policy"]] == "True"]
      scored = [r for r in kept if r["center_error_m"]]
      self.assertEqual([int(s[k]) for k in ("images", "kept", "scored")], [95, len(kept), len(scored)])
      self.assertEqual(int(s["bars_inside_rejected"]), sum(r["bar_outside"] == "False" and r not in kept for r in batch))
      self.assertEqual(int(s["bars_outside"]), sum(r["bar_outside"] == "True" for r in scored))
      self.assertEqual(int(s["center_misses"]), sum(r["center_miss"] == "True" for r in scored))
      self.assertEqual(int(s["on_road_off_lane"]), sum(r["road_at_center"] == "1" and r["lane_at_center"] == "0" for r in kept))
      if scored:
        self.assertAlmostEqual(float(s["mae_m"]), sum(abs(float(r["center_error_m"])) for r in scored) / len(scored), delta=.000011)
      else:
        self.assertFalse(s["mae_m"])
    black = [r for r in cases if r["mode"] == "black"]
    self.assertTrue(all(r["width_ok"] == "True" and r["prob_ok"] == "False" for r in black))
    baseline = {r["key"]: r for r in cases if r["mode"] == "aligned"}
    self.assertLess(float(baseline["um_000045"]["center_error_m"]), -7.)
    near_edge = baseline["um_000084"]
    self.assertEqual((near_edge["center_miss"], near_edge["lane_at_center"], near_edge["road_at_center"]), ("False", "0", "1"))
