"""Paired checks on delayed depth inputs, capture scoring and additional warning controls."""
from types import SimpleNamespace
import unittest

import numpy as np

from openpilot.tools.corolla_sil import edge_other as eo
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


class TestDesign(unittest.TestCase):
  def test_no_overlap_or_cherry_picking_by_outcome(self):
    speed = np.ones(201)
    speed[0] = .49
    speed[1] = .5
    existing = [65, 130]
    self.assertIsNone(eo.anchor([0, 33, 97, 98, 162, 169], existing, speed))
    self.assertEqual(eo.anchor([168, 1, 33, 32, 97], existing, speed), 1)
    self.assertEqual(eo.anchor([168, 65], existing, speed), 168)

  def test_new_proposal_keeps_nominal_depth_and_delay(self):
    frames = np.array([0., 1., 2., 2., 3., 32.])
    points = np.column_stack([frames, np.ones((len(frames), 4))])
    original = np.array([False, True, False, False, False, False])
    proposal = np.array([False, True, True, False, False, False])
    pred = SimpleNamespace(original=original, proposed=proposal, z=np.arange(10., 16.))
    edge = np.array([False, True, True, True, True, True])
    check = SimpleNamespace(base=SimpleNamespace(reference=pred, selected=proposal), selected=edge)
    old, near, selected, extended = eo.schedules(points, check, 1)
    self.assertEqual(len(selected), eo.HORIZON + 1)
    self.assertEqual(old[eo.LAG], (11.,))
    self.assertEqual(near, extended)
    self.assertEqual(near[eo.LAG+1], (12.,))
    self.assertEqual(selected[eo.LAG+1], (12., 13.))
    self.assertEqual(selected[eo.LAG+2], (14.,))
    self.assertEqual(sum(map(len, selected)), 4)
    check.selected[1] = False
    with self.assertRaises(ValueError):
      eo.schedules(points, check, 1)


class TestEvidence(unittest.TestCase):
  def test_added_captures_not_independent_people(self):
    rows = read("edge_capture_added")
    self.assertEqual((len(rows), len({(r["seq"], r["frame"], r["track"]) for r in rows})), (68, 68))
    motion = {r["seq"]: r for r in read("motion")}
    for total in read("edge_capture"):
      subset = [r for r in rows if r["seq"] == total["seq"]]
      self.assertEqual(len(subset), int(total["added"]))
      for k in ("early", "later", "unknown", "clear", "unmatched"):
        self.assertEqual(sum(r["outcome"] == k for r in subset), int(total["added_"+k]))
    identities = set()
    for r in rows:
      self.assertEqual((r["taller"], r["shorter"], r["extended"]), ("True", "False", "False"))
      self.assertLessEqual(float(r["z_m"]), 20.)
      self.assertEqual(bool(r["person"]), r["outcome"] != "unmatched")
      self.assertEqual(bool(r["entry_s"]), r["outcome"] in ("early", "later"))
      if r["entry_s"]:
        self.assertEqual(float(r["entry_s"]) <= 1.7, r["outcome"] == "early")
        self.assertLessEqual(float(r["entry_s"]), 3.2)
        self.assertLess(float(motion[r["seq"]]["speed_max_mps"]), .1)
        self.assertLess(float(r["speed_mps"]), .1)
        identities.add((r["seq"], r["person"]))
    self.assertEqual(len(identities), 10)

  def test_identity_and_unmatched_capture_counts(self):
    prior = [r for r in read("near_capture") if r["limit_m"] == "20"]
    rows = read("edge_capture")
    self.assertEqual(tuple(int(r["seq"]) for r in rows), eo.crossing_other.KEYS)
    for row, base in zip(rows, prior, strict=True):
      for key in ("seq", "frames", "labels", "people", "captures", "positive", "negative", "later_only", "unknown",
                  "future_only", "matched", "matched_positive", "positive_frames", "events"):
        self.assertEqual(row[key], base[key])
      self.assertEqual(int(row["hits"]) + int(row["misses"]), int(row["positive"]))
      for field, delta in (("warnings", "added"), ("hits", "added_early"), ("later_hits", "added_later"),
                           ("extended_negative_warn", "added_clear"), ("extended_unknown_warn", "added_unknown"),
                           ("unmatched_warn", "added_unmatched"), ("negative_warn", "exclusive_negative"),
                           ("unknown_warn", "exclusive_unknown"), ("extra_frames", "exclusive_extra_frames")):
        self.assertEqual(int(base[field]) + int(row[delta]), int(row[field]))
      self.assertEqual(row["added"], row["exclusive"])
      self.assertEqual(row["added_early"], row["exclusive_hits"])
      self.assertEqual(int(row["added"]), int(row["added_taller"]) + int(row["added_shorter"]) - int(row["added_both"]))
      self.assertEqual(int(row["added"]), sum(int(row["added_"+k]) for k in ("early", "later", "clear", "unknown", "unmatched")))
      self.assertEqual(row["added_outside_extended"], row["added"])
    sums = [sum(int(r[k]) for r in rows) for k in ("added_taller", "added_shorter", "added_early", "added_later",
                                                   "added_clear", "added_unknown", "added_unmatched")]
    self.assertEqual(sums, [68, 0, 3, 13, 26, 13, 13])
    self.assertEqual({r["seq"] for r in rows if int(r["added_early"])+int(r["added_later"])}, {"16", "17"})

  def test_paired_controls_and_identical_inputs(self):
    prior = [r for r in read("near_stress") if r["limit_m"] == "20"]
    rows = read("edge_stress")
    keys = {(r["seq"], r["start"], r["plant"]) for r in rows}
    self.assertEqual((len(rows), len(keys)), (34, 34))
    for row, base in zip(rows, prior, strict=True):
      for key in ("seq", "start", "plant", "initial_kph", "capture_kph", "original_boxes"):
        self.assertEqual(row[key], base[key])
      self.assertEqual(row["near_extra"], base["kept_extra"])
      for key in (*eo.FIELDS, "peak_decel", "speed_loss_kph"):
        self.assertEqual(row["near_"+key], base[key])
      added = int(row["added"])
      self.assertLessEqual(int(row["added_initial"]), added)
      self.assertEqual(int(row["distinct"]), 1 + int(int(row["near_extra"]) > 0) + int(added > 0))
      if added:
        self.assertLessEqual(1.2, float(row["first_added_s"]))
        self.assertEqual(float(row["first_added_s"]) == 1.2, bool(int(row["added_initial"])))
      else:
        self.assertFalse(row["first_added_s"])
        for key in row.keys() & base.keys():
          self.assertEqual(row[key], base[key])
        self.assertEqual((float(row["vs_near_speed_loss_kph"]), float(row["vs_near_speed_gain_kph"])), (0., 0.))

  def test_nonoverlapping_pressure_windows(self):
    extra = read("edge_stress_extra")
    starts = {(r["seq"], r["pressure_start"]) for r in read("edge_capture") if r["pressure_start"]}
    self.assertEqual(starts, {("4", "198")})
    self.assertEqual(len(extra), 2*len(starts))
    self.assertEqual({(r["seq"], r["start"], r["plant"]) for r in extra},
                     {(*key, p) for key in starts for p in ("nominal", "slow")})
    for r in extra:
      self.assertGreater(int(r["added_initial"]), 0)
      self.assertEqual(float(r["first_added_s"]), (eo.WARM+eo.LAG)/10.)
      self.assertEqual((r["original_boxes"], r["near_extra"], r["added"]), ("0", "0", "3"))
      self.assertFalse(r["near_wait_s"])
      self.assertGreater(float(r["vs_near_speed_loss_kph"]), 12.)
      self.assertGreater(float(r["peak_decel"]), 2.)
      self.assertGreater(float(r["max_path_z_error_m"]), 6.)
      for other in read("edge_stress"):
        if r["seq"] == other["seq"]:
          self.assertGreater(abs(int(r["start"])-int(other["start"])), eo.HORIZON)

  def test_compare_to_the_same_baseline(self):
    rows = read("edge_stress")
    self.assertEqual(sum(int(r["distinct"]) for r in rows), 80)
    self.assertEqual(sum(bool(r["first_added_s"]) for r in rows), 16)
    for field, expected in (("near_speed_loss_kph", 24), ("speed_loss_kph", 26), ("vs_near_speed_loss_kph", 6)):
      self.assertEqual(sum(float(r[field]) >= .5 for r in rows), expected)
    for r in rows + read("edge_stress_extra"):
      self.assertFalse(any(r[prefix+f] for prefix in ("", "near_") for f in ("contact_s", "gps_contact_s", "stop_s")))
      self.assertAlmostEqual(float(r["common_end_s"]), (eo.WARM + eo.HORIZON)/10.)
      self.assertAlmostEqual(float(r["original_at_difference_kph"]) - float(r["at_difference_kph"]),
                             float(r["speed_loss_kph"]), delta=.000011)
      # The maxima against the two references can occur at different times.
      self.assertLessEqual(float(r["speed_loss_kph"]), float(r["near_speed_loss_kph"]) + float(r["vs_near_speed_loss_kph"]) + .00002)
