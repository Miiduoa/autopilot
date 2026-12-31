"""Check frozen thresholds and paired results without requiring stereo caches."""
from collections import Counter
import unittest

import numpy as np

from openpilot.tools.corolla_sil import camera_tile_holdout as holdout
from openpilot.tools.corolla_sil.test_camera_tiles import flags, totals
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read

PAIRS = ("left", "stereo")
ONSETS = {16: (30, 90, 150), 17: (30, 75, 120)}


class TestTileHoldout(unittest.TestCase):
  def test_threshold_in_one_view_only(self):
    for a, b, expected in ((4, 4, False), (7, 7, False), (8, 0, True), (0, 8, True)):
      self.assertEqual(holdout.broad({"narrow64": a, "wide64": b}), expected)

  def test_views_on_one_source_frame(self):
    image = np.full((1, 3, 6, 128, 256), 32, np.uint8)
    image[:, :, 0] = 128
    image[:, 0, :4, :32, :32] = 80  # One 64 px block in left narrow.
    image[:, 1, :4] = 16           # Entire left wide.
    image[:, 2, :4, :32] = 48      # First 64 rows of right wide.
    left, stereo = holdout.evaluate(16, image, ())
    self.assertEqual((left["narrow64"], left["wide64"], left["whole"]), (1, 105, True))
    self.assertEqual((stereo["narrow64"], stereo["wide64"], stereo["whole"]), (1, 15, False))
    with self.assertRaises(ValueError):
      holdout.evaluate(16, image[:, :2], ())


class TestTileHoldoutEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.rows = read("camera_tile_holdout")
    cls.data = {(r["pair"], int(r["seq"]), int(r["frame"]), r["arm"]): r for r in cls.rows}

  def test_grid_thresholds_and_shared_narrow(self):
    self.assertEqual(holdout.ONSETS, ONSETS)
    self.assertEqual(len(self.data), len(self.rows))
    self.assertEqual(len(self.rows), 2 * (354 + 6 * 6 * 12))
    expected = {(p, s, f, "clean") for p in PAIRS for s, n in ((16, 209), (17, 145)) for f in range(n)}
    for p in PAIRS:
      for s, starts in ONSETS.items():
        for t in starts:
          for j in range(6):
            for arm in holdout.camera_tiles.ARMS:
              key = (p, s, t + j, arm)
              expected.add(key)
              r = self.data[key]
              self.assertEqual((int(r["onset"]), int(r["step"])), (t, j))
    self.assertEqual(set(self.data), expected)
    for (pair, seq, frame, arm), r in self.data.items():
      if arm == "clean":
        self.assertEqual((r["onset"], r["step"]), ("", ""))
      elif r["step"] == "5":
        clean = self.data[pair, seq, frame, "clean"]
        self.assertEqual({k: v for k, v in r.items() if k not in ("arm", "onset", "step")},
                         {k: v for k, v in clean.items() if k not in ("arm", "onset", "step")})
      self.assertEqual(r["whole"], str(int(r["min_span"]) <= 8))
      for size, limit in (("32", 128), ("64", 105)):
        self.assertEqual(r["narrow" + size], self.data["left", seq, frame, arm]["narrow" + size])
        counts = [int(r[view + size]) for view in ("narrow", "wide")]
        self.assertTrue(0 <= min(counts) <= max(counts) <= limit)
        self.assertEqual(r["tile" + size], str(any(counts)))
      self.assertEqual(r["broad"], str(flags(r)[3]))

  def test_false_positives_on_unmodified_images(self):
    clean = {(s, f): r for (p, s, f, arm), r in self.data.items() if p == "left" and arm == "clean"}
    right = {(s, f): self.data["stereo", s, f, "clean"] for s, f in clean}
    self.assertEqual(totals(clean.values()), (0, 354, 60, 0))
    self.assertEqual(totals(right.values()), (0, 354, 10, 0))
    self.assertEqual(Counter((flags(clean[k])[2], flags(right[k])[2]) for k in clean),
                     Counter({(False, False): 294, (True, False): 50, (True, True): 10}))
    for r in (*clean.values(), *right.values()):
      self.assertEqual(r["narrow64"], "0")
      if r["tile64"] == "True":
        self.assertEqual((r["seq"], r["wide64"]), ("16", "1"))
    # The first recovered frame in this window also flags on the left clean image.
    self.assertEqual((clean[16, 155]["tile64"], right[16, 155]["tile64"]), ("True", "False"))

  def test_injections_and_controls_against_the_same_frames(self):
    # Any low-contrast 64 px block, then the frozen same-view count threshold.
    counts = {"black": (30, 30), "patch": (30, 30), "wide_top": (30, 30),
              "aligned32": (0, 0), "shifted32": (0, 0), "stripe16": (0, 0),
              "gray3": (30, 0), "gray6": (0, 0), "veil": (15, 0),
              "low_light": (30, 7), "overexpose": (30, 10), "low_texture": (30, 28)}
    self.assertEqual(set(counts), set(holdout.camera_tiles.ARMS))
    for (p, seq, frame, arm), r in self.data.items():
      if arm != "clean" and r["step"] != "5":
        self.assertEqual(flags(r), flags(self.data["left", seq, frame, arm]))
        self.assertEqual(flags(self.data[p, seq, frame, "clean"]), (False, True, False, False))
    for pair in PAIRS:
      for arm, values in counts.items():
        rows = [r for r in self.rows if r["pair"] == pair and r["arm"] == arm]
        self.assertEqual(totals(r for r in rows if r["step"] != "5"), (30 if arm == "black" else 0, 30, *values))
        self.assertEqual(totals(r for r in rows if r["step"] == "5"), (0, 6, int(pair == "left"), 0))
