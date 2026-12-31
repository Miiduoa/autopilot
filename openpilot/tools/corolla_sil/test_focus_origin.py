"""Synthetic and frozen-evidence checks for anonymous crossing attribution."""
from itertools import product
from types import SimpleNamespace
import unittest

import numpy as np

from openpilot.tools.corolla_sil import focus_origin as fo
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


class TestOrigin(unittest.TestCase):
  def test_partition_obeys_receipt_and_track(self):
    frames = np.r_[39, 52:64, 67, 68, 89, 160, 161]
    tracks = np.r_[4, [4]*12, 5, 5, 7, 9, 9]
    stream = SimpleNamespace(frames=frames, tracks=tracks)
    included = frames != 68
    parts = fo.partitions(stream, included, 40, 165, 5)
    np.testing.assert_array_equal(frames[parts["single"]], [52])
    np.testing.assert_array_equal(frames[parts["B"]], [67])
    np.testing.assert_array_equal(frames[parts["L"]], [89, 160])
    np.testing.assert_array_equal(parts["extra"], parts["A"] | parts["B"] | parts["L"])
    np.testing.assert_array_equal(parts["A"], parts["head"] ^ parts["tail"])
    self.assertFalse((parts["head"] & parts["tail"]).any())
    self.assertFalse(parts["prior"].any())
    with self.assertRaises(ValueError):
      fo.partitions(stream, included & (frames != 59), 40, 165, 5)
    with self.assertRaises(ValueError):
      fo.partitions(stream, np.ones_like(included), 40, 165, 5)

  def test_attribute_censors_inclusive_ticks_and_keeps_ties(self):
    rows = [{"receipt_s": .2, "chosen": [4, 5, 6], "owner": 5}, {"receipt_s": .2, "chosen": [4, 5], "owner": 8},
            {"receipt_s": .2, "chosen": [], "owner": -1}, {"receipt_s": .3, "chosen": [6], "owner": 8}]
    summary, seen = fo.attribute(rows, .25)
    self.assertEqual([p["ticks"] for p in seen], [2, 2, 0])
    self.assertEqual(summary, {"pick5_s": .2, "pick8_s": .2, "last5_s": .25, "last8_s": .25})
    self.assertEqual(fo.attribute(rows, .199)[1], [])
    self.assertEqual(fo.attribute(rows, .3)[0]["last8_s"], .3)
    self.assertEqual(rows[0]["chosen"], [4, 5, 6])

  def test_entry_no_extrapolation_past_first_contact(self):
    gt = np.zeros((4, 11))
    gt[:, [0, 1, 6, 8]] = [[0., 5, 0., 9.], [1., 5, 2.4, 11.], [2., 8, 2.4, 10.], [3., 8, 0., 10.]]
    t = np.arange(31)/100.
    result = SimpleNamespace(t=t, cols={"x": t*10.})
    row = fo.crossing(gt, result, .2499)
    self.assertEqual(row, {"p5_end_s": .05, "p5_relative_m": 8., "p8_begin_s": .25, "p8_relative_m": None})
    self.assertEqual(fo.crossing(gt, result, .25)["p8_relative_m"], 6.)

  def test_paired_cut_never_reopens(self):
    scene = SimpleNamespace(poses=np.zeros((4, 4, 4)))
    def trace(gaps):
      return SimpleNamespace(t=np.arange(31)*.01, cols={"x": np.interp(np.arange(31), np.arange(4)*10, gaps)})
    cut = fo.cuts(scene, trace([0., 1., 6., 1.]), trace([0., 2., 1., 3.]))
    self.assertEqual(list(cut.values()), [0., .1, .1, .3])


class TestEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    rows = read("focus_origin")
    cls.by = {(r["run"], r["arm"], r["pose"]): r for r in rows}
    assert len(cls.by) == len(rows) == 96

  def test_complete_design_and_prefixes(self):
    self.assertEqual(set(self.by), set(product(fo.RUNS, fo.ARMS, ("integrated", "gps"))))
    for (run, arm, pose), row in self.by.items():
      later = 5 if run == "78" else 4
      amounts = (0, 12, 1, 13, later, 12+later, 1+later, 13+later, 1, 6, 6, 12+later)
      self.assertEqual(int(row["added"]), amounts[fo.ARMS.index(arm)])
      end = float(row["end_s"])
      ref = self.by[run, "prior", pose]
      self.assertEqual(float(row["common_s"]), min(end, float(ref["end_s"])))
      for t in ("wait_s", "nearest_s", "pick5_s", "last5_s", "pick8_s", "last8_s", "plan_s", "pcm_s", "decel_s"):
        if row[t]:
          self.assertLessEqual(float(row[t]), end)
      cuts = [float(row[f"m{k}_paired_s"]) for k in fo.focus_drift.LIMITS]
      self.assertEqual(cuts, sorted(cuts))
      if row["contact_s"]:
        self.assertEqual(row["contact_s"], row["end_s"])
        self.assertEqual(row["contact_ids"], row["nearest"])
        self.assertEqual(float(row["gap_m"]), 0.)
      else:
        self.assertGreater(float(row["gap_m"]), 0.)
      for prefix, milestone in (("p5", "end"), ("p8", "begin")):
        self.assertEqual(bool(row[prefix+"_relative_m"]), float(row[f"{prefix}_{milestone}_s"]) <= end)

  def test_reproduces_both_poses_and_cutoffs(self):
    old = {(r["run"], r["mode"]): r for r in read("focus_replay")}
    cuts = {(r["run"], r["mode"]): r for r in read("focus_drift")}
    for run, arm in product(fo.RUNS, ("prior", "extra", "late")):
      ref = old[run, arm]
      r = self.by[run, arm, "integrated"]
      for k in ("contact_type", "first_s", "wait_s", "added", "decel_s", "peak_decel", "slower_kph"):
        self.assertEqual(r[k], ref[k])
      self.assertEqual(r["contact_ids"], ref["contact_id"])
      for pose, prefix in (("integrated", ""), ("gps", "gps_")):
        row = self.by[run, arm, pose]
        for k in ("contact_s", "gap_m", "impact_kph"):
          self.assertEqual(row[k], ref[prefix+k])
        if arm != "prior":
          for limit in fo.focus_drift.LIMITS:
            k = f"m{limit}_paired_s"
            self.assertEqual(row[k], cuts[run, arm][k])

  def test_tagged_choices_and_timing(self):
    data = read("focus_origin_packets")
    self.assertEqual(len(data), 1323)
    by = {}
    for p in data:
      key = p["run"], p["arm"], p["pose"]
      row = self.by[key]
      by.setdefault(key, []).append(p)
      lag = float(row["delay_s"]) + .1*(p["arm"] == "late" and p["source"] == "focus")
      self.assertAlmostEqual((int(p["frame"])-int(row["start"]))/10.+lag, float(p["receipt_s"]))
      self.assertLessEqual(float(p["receipt_s"]), float(row["end_s"]))
      if p["source"] == "focus" and p["track"] in ("4", "5"):
        self.assertEqual(p["owner"], {"4": "5", "5": "8"}[p["track"]])
      if int(p["ticks"]):
        self.assertLessEqual(float(p["receipt_s"]), float(p["pick_s"]))
        self.assertLessEqual(float(p["pick_s"]), float(p["last_s"]))
        self.assertLessEqual(float(p["last_s"]), float(row["end_s"]))
      else:
        self.assertFalse(p["pick_s"] or p["last_s"])
    self.assertEqual(len(by), 4*3*2)
    for key, packets in by.items():
      row = self.by[key]
      self.assertEqual(min(float(p["pick_s"]) for p in packets if p["pick_s"]), float(row["wait_s"]))
      if row["arm"] == "extra":
        frames = [int(p["frame"]) for p in packets if p["source"] == "focus" and p["pick_s"] and p["track"] in ("4", "5")]
        self.assertEqual(frames, [*range(52, 64), 67])
      for person in ("5", "8"):
        chosen = [p for p in packets if p["owner"] == person and p["pick_s"]]
        self.assertEqual(min((float(p["pick_s"]) for p in chosen), default=None), float(v) if (v := row[f"pick{person}_s"]) else None)
        self.assertEqual(max((float(p["last_s"]) for p in chosen), default=None), float(v) if (v := row[f"last{person}_s"]) else None)

  def test_shift_in_first_contact_is_reproduced_by_one_track(self):
    for run, pose in product(fo.RUNS, ("integrated", "gps")):
      for arm in ("A", "B", "AB", "L", "AL", "BL"):
        row = self.by[run, arm, pose]
        ref = self.by[run, "extra" if "A" in arm else "prior", pose]
        for key in ("contact_ids", "contact_type", "contact_s", "impact_kph"):
          self.assertEqual(row[key], ref[key])
      full = self.by[run, "extra", pose]
      self.assertEqual(full["contact_ids"], "8")
      self.assertEqual(full["wait_s"], full["pick5_s"])
      self.assertLess(float(full["pick5_s"]), float(full["pick8_s"]))
      self.assertGreater(float(full["contact_s"]), float(full["m10_paired_s"]))
    self.assertEqual(self.by["78", "head", "integrated"]["contact_ids"], "7")
    self.assertEqual(self.by["78", "head", "gps"]["contact_ids"], "8")

  def test_relative_position_at_entry_and_paired_drift(self):
    for row in self.by.values():
      # None of these comparisons survives a paired ten-metre cutoff to
      # either an actual hit or a fully observed no-contact ending.
      self.assertLess(float(row["m10_paired_s"]), float(row["end_s"]))
      if row["contact_ids"] == "8":
        offset = float(row["p8_relative_m"])
        if row["contact_type"] == "side":
          self.assertEqual(row["p8_begin_s"], row["contact_s"])
          self.assertTrue(-4.93 <= offset <= .30)
        else:
          self.assertEqual(row["contact_type"], "front")
          self.assertGreater(offset, .30)
          self.assertGreater(float(row["contact_s"]), float(row["p8_begin_s"]))
    for run in ("86", "88", "89"):
      before = self.by[run, "prior", "integrated"]
      self.assertLess(float(before["p8_relative_m"]), -4.93)
      self.assertGreater(float(before["p8_begin_s"]), float(before["nearest_s"]))
      self.assertEqual(self.by[run, "single", "integrated"]["contact_ids"], "8")
    self.assertFalse(self.by["78", "prior", "integrated"]["p8_relative_m"])
    self.assertEqual(self.by["78", "late", "integrated"]["nearest"], "7")
