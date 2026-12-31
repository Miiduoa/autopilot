"""Source-frame spatial integrity diagnostics. No model runtime or raw images needed."""
from collections import deque
import unittest

import numpy as np

from openpilot.tools.corolla_sil import camera_tiles as ct
from openpilot.tools.corolla_sil import road_health as rh
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


def textured() -> np.ndarray:
  # Every 2x2 square has Y values 32 and 132, including isolated parity planes.
  image = np.full((2, 6, 128, 256), 32, dtype=np.uint8)
  image[:, 0] = 132
  return image


class TestCameraTiles(unittest.TestCase):
  def test_matches_full_resolution_luma(self):
    image = textured()
    image[0, :4, :32, 16:48] = 70
    image[1, :4, 32:48, :16] = 50
    result = ct.inspect(image)
    for v, name in enumerate(("narrow", "wide")):
      y = np.empty((256, 512), dtype=np.uint8)
      for i in range(4):
        y[i // 2::2, i % 2::2] = image[v, i]
      for size in (32, 64):
        n = sum(int(np.ptp(y[j:j + size, i:i + size])) <= 8
                for i in range(0, 513 - size, 32) for j in range(0, 257 - size, 32))
        self.assertEqual(result[f"{name}{size}"], n)
    self.assertEqual((result["narrow32"], result["wide32"], result["narrow64"], result["wide64"]), (4, 1, 1, 0))
    self.assertFalse(result["whole"])

  def test_joint_contrast_boundary_and_chroma(self):
    image = textured()
    image[0, :4, :32, :32] = 120
    image[0, :4, :16, :16] = 128
    self.assertTrue(ct.inspect(image)["tile64"])
    image[0, :4, :16, :16] = 129
    stats = ct.inspect(image)
    self.assertTrue(stats["tile32"])
    self.assertFalse(stats["tile64"])
    image[:, 4:] = 255
    self.assertEqual(ct.inspect(image), stats)
    with self.assertRaises(ValueError):
      ct.inspect(image[:1])

  def test_shared_patch_and_position_effect(self):
    image = textured()
    arms = {arm: ct.inject(image, arm, np.random.default_rng(4)) for arm in ct.ARMS}
    original = rh.inject(deque([image] * 4), image, "patch", np.random.default_rng(4))
    np.testing.assert_array_equal(arms["patch"], original)
    np.testing.assert_array_equal(image, textured())
    self.assertEqual(ct.inspect(arms["patch"])["narrow64"], 45)
    self.assertEqual(ct.inspect(arms["wide_top"])["wide64"], 15)
    self.assertTrue(ct.inspect(arms["aligned32"])["tile32"])
    self.assertFalse(ct.inspect(arms["shifted32"])["tile32"])
    self.assertTrue(ct.inspect(arms["gray3"])["tile64"])
    self.assertFalse(ct.inspect(arms["gray6"])["tile64"])
    self.assertTrue(ct.inspect(arms["black"])["whole"])
    for arm in ct.CONTROLS:
      np.testing.assert_array_equal(arms[arm][:, 4:], image[:, 4:])
    with self.assertRaises(ValueError):
      ct.inject(image, "delay", np.random.default_rng(1))

  def test_single_frame_only_and_recovery(self):
    # Identical successive frames cannot themselves trigger a spatial check.
    stream = [textured()] * 6
    rows = ct.evaluate(15, stream, 6, (0,))
    self.assertEqual(len(rows), 6 * (1 + len(ct.ARMS)))
    self.assertFalse(any(r["tile32"] for r in rows if r["arm"] == "clean" or r["step"] == 5))
    self.assertEqual(sum(r["tile64"] for r in rows if r["arm"] == "patch"), 5)
    for onsets in ((-1,), (1,), (0, 0)):
      with self.assertRaises(ValueError):
        ct.evaluate(15, stream, 6, onsets)
    with self.assertRaises(ValueError):
      ct.evaluate(15, stream, 7, (0,))


def flags(row: dict) -> tuple[bool, ...]:
  # The last comparison was added after inspecting these two clips. Count overlapping
  # 64 px squares in one view, never pool counts between the two views.
  broad = max(int(row[k]) for k in ("narrow64", "wide64")) >= 8
  return (*(row[k] == "True" for k in ("whole", "tile32", "tile64")), broad)


def totals(rows) -> tuple[int, ...]:
  return tuple(sum(values) for values in zip(*(flags(r) for r in rows), strict=True))


class TestCameraTileEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.rows = read("camera_tiles")
    cls.clean = {(int(r["seq"]), int(r["frame"])): r for r in cls.rows if r["arm"] == "clean"}

  def test_grid_and_whole_frame_agreement(self):
    self.assertEqual(len(self.rows), 1435 + 10 * 6 * 12)
    self.assertEqual(set(self.clean), {(seq, i) for seq, n in ((15, 376), (19, 1059)) for i in range(n)})
    prior = {(r["seq"], r["frame"], r["arm"]): r for r in read("road_health")}
    expected = {(s, t, arm, j) for s, starts in ct.rd.ONSETS.items() for t in starts for arm in ct.ARMS for j in range(6)}
    for r in self.rows:
      seq, frame, arm = int(r["seq"]), int(r["frame"]), r["arm"]
      if arm == "clean":
        self.assertEqual((r["onset"], r["step"]), ("", ""))
      else:
        step = int(r["step"])
        expected.remove((seq, int(r["onset"]), arm, step))
        self.assertEqual(frame, int(r["onset"]) + step)
        if step == 5:
          for k in ("min_span", "narrow32", "wide32", "narrow64", "wide64"):
            self.assertEqual(r[k], self.clean[seq, frame][k])
      if arm in ("clean", "black", "patch"):
        self.assertEqual(r["min_span"], prior[r["seq"], r["frame"], arm]["min_span"])
      self.assertEqual(r["whole"], str(int(r["min_span"]) <= 8))
      for size, limit in (("32", 128), ("64", 105)):
        counts = [int(r[v + size]) for v in ("narrow", "wide")]
        self.assertTrue(0 <= min(counts) <= max(counts) <= limit)
        self.assertEqual(r["tile" + size], str(any(counts)))
      if r["tile64"] == "True":
        self.assertEqual(r["tile32"], "True")
    self.assertFalse(expected)

  def test_clean_fault_control_and_recovery_counts(self):
    self.assertEqual(totals(self.clean.values()), (0, 1265, 460, 0))
    self.assertEqual([sum(r["tile64"] == "True" for (s, _), r in self.clean.items() if s == key) for key in (15, 19)], [370, 90])
    # For each arm: any 64, newly flagged vs paired clean, post-hoc >=8 in one view.
    counts = {"black": (50, 25, 50), "patch": (50, 25, 50), "wide_top": (50, 25, 50),
              "aligned32": (25, 0, 0), "shifted32": (25, 0, 0), "stripe16": (25, 0, 0),
              "gray3": (50, 25, 0), "gray6": (25, 0, 0), "veil": (46, 21, 15),
              "low_light": (47, 22, 20), "overexpose": (37, 12, 25), "low_texture": (50, 25, 50)}
    self.assertEqual(set(counts), set(ct.ARMS))
    for arm, (any64, new, broad) in counts.items():
      injected = [r for r in self.rows if r["arm"] == arm and r["step"] != "5"]
      recovery = [r for r in self.rows if r["arm"] == arm and r["step"] == "5"]
      paired = [self.clean[int(r["seq"]), int(r["frame"])] for r in injected]
      self.assertEqual((len(injected), len(recovery)), (50, 10))
      self.assertEqual(totals(paired), (0, 50, 25, 0))
      self.assertEqual(totals(injected), (50 if arm == "black" else 0, 50, any64, broad), arm)
      self.assertEqual(totals(recovery), (0, 10, 5, 0))
      self.assertEqual(sum(flags(r)[2] and not flags(c)[2] for r, c in zip(injected, paired, strict=True)), new)

  def test_wrong_view_can_already_be_flagged(self):
    base = self.clean[15, 30]
    self.assertEqual((base["narrow64"], base["wide64"]), ("0", "4"))
    for r in self.rows:
      if r["arm"] in ("clean", "black", "wide_top", *ct.CONTROLS) or r["step"] == "5":
        continue
      clean = self.clean[int(r["seq"]), int(r["frame"])]
      self.assertEqual((r["wide32"], r["wide64"]), (clean["wide32"], clean["wide64"]))
      self.assertEqual(clean["narrow64"], "0")
      if r["arm"] != "veil":
        expected = {"patch": 45, "gray3": 2}.get(r["arm"], 0)
        self.assertEqual(int(r["narrow64"]), expected)
