"""Recount paired stereo fault observations and compare clean outputs with the earlier monocular replays."""
from collections import Counter
from decimal import Decimal
import unittest

from openpilot.tools.corolla_sil.test_moving_replay_evidence import read
from openpilot.tools.corolla_sil.test_road_dropout_evidence import UNIT, WINDOWS

ARMS = ("clean", "delay3", "wide3", "both3", "patch")


class TestCameraInferenceEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    rows = read("camera_inference")
    cls.ticks = {(int(r["seq"]), int(r["onset"]), r["arm"], int(r["tick"])): r for r in rows}
    if len(cls.ticks) != len(rows):
      raise ValueError("Duplicate stereo observation")
    cls.frames = {(seq, start, arm, t // 2): r for (seq, start, arm, t), r in cls.ticks.items() if t % 2 == 0}

  def test_windows_and_repeated_ticks(self):
    self.assertEqual(set(self.ticks), {(seq, start, arm, t) for seq, start in WINDOWS for arm in ARMS for t in range(20)})
    self.assertEqual((len(self.ticks), len(self.frames)), (1000, 500))
    # All arms share the same source clock. Frame denotes evaluation time, even for stale pixels.
    self.assertEqual(len({(seq, t) for seq, start in WINDOWS for t in range(start - 20, start + 10)}), 300)
    self.assertEqual(len({(seq, int(r["frame"])) for (seq, _, _, _), r in self.frames.items()}), 100)
    self.assertEqual(Counter((arm, i < 5) for _, _, arm, i in self.frames), {(arm, phase): 50 for arm in ARMS for phase in (False, True)})
    for (seq, start, arm, i), r in self.frames.items():
      self.assertEqual(int(r["frame"]), start + i)
      self.assertEqual(self.ticks[seq, start, arm, 2 * i + 1], {**r, "tick": str(2 * i + 1)})

  def test_each_delta_uses_the_clean_stereo_reference(self):
    for (seq, start, arm, tick), r in self.ticks.items():
      ref = self.ticks[seq, start, "clean", tick]
      self.assertEqual(r["ref_both"], ref["both"])
      for k in ("center_m", "width_m", "p_min", "delta_m"):
        v = Decimal(r[k])
        self.assertTrue(v.is_finite())
        self.assertEqual(v, v.quantize(UNIT))
      self.assertGreater(Decimal(r["width_m"]), 0)
      self.assertTrue(0 <= Decimal(r["p_min"]) <= 1)
      # The three fields were rounded separately to five decimal places.
      difference = Decimal(r["center_m"]) - Decimal(ref["center_m"])
      self.assertLessEqual(abs(difference - Decimal(r["delta_m"])), 0 if arm == "clean" else UNIT)
      for field, flag in (("p_min", "both"), ("delta_m", "drift")):
        margin = abs(Decimal(r[field])) - Decimal(".5")
        self.assertGreater(abs(margin), UNIT / 2)
        self.assertEqual(r[flag], str(margin >= 0))

  def test_previous_clean_run_matches_timing_but_uses_another_wide_view(self):
    rows = [r for r in read("road_dropout") if r["arm"] == "clean" and int(r["tick"]) < 20]
    prior = {(int(r["seq"]), int(r["onset"]), int(r["tick"])): r for r in rows}
    self.assertEqual((len(rows), len(prior)), (200, 200))
    changes = {}
    for (seq, start, tick), old in prior.items():
      now = self.ticks[seq, start, "clean", tick]
      self.assertEqual((now["frame"], now["both"]), (old["source_frame"], old["both"]))
      if tick % 2 == 0:
        changes[seq, int(now["frame"])] = abs(Decimal(now["center_m"]) - Decimal(old["center_m"]))
    self.assertEqual(len(changes), 100)
    self.assertEqual(sum(changes.values()) / 100, Decimal(".0212395"))
    self.assertEqual(max(changes.items(), key=lambda p: p[1]), ((19, 353), Decimal(".08620")))

  def test_confidence_crossings_and_recovery(self):
    confident = {key for key, r in self.frames.items() if r["both"] == "True"}
    clean = {(seq, start, i) for seq, start, arm, i in confident if arm == "clean"}
    self.assertEqual(clean, {(15, 30, i) for i in range(10)})
    # These are crossings of the two-line probability threshold, not accuracy against labels.
    gains = {key for key in confident if self.frames[key]["ref_both"] == "False"}
    losses = {key for key, r in self.frames.items() if r["ref_both"] == "True" and key not in confident}
    expected_gains = {(19, 155, arm, i) for arm in ("delay3", "both3") for i in (0, 1)}
    expected_losses = {(15, 30, arm, i) for arm in ("delay3", "both3") for i in (5, 6)}
    self.assertEqual(gains, expected_gains | {(19, 155, "patch", 1)})
    self.assertEqual(losses, expected_losses | {(15, 30, "patch", i) for i in range(5)})

  def test_peak_signed_shifts_during_fault_and_recovery(self):
    # Each pair is the frame and signed change at the largest absolute shift in 0019.
    peaks = {"delay3": ((754, "-.42237"), (355, ".43770")), "wide3": ((754, "-.05660"), (905, "-.03684")),
             "both3": ((754, "-.47465"), (355, ".47449")), "patch": ((752, "-.78755"), (356, ".45979"))}
    for arm, phases in peaks.items():
      for recovery, (frame, shift) in enumerate(phases):
        group = [r for (_, _, a, i), r in self.frames.items() if a == arm and (i >= 5) == bool(recovery)]
        peak = max(group, key=lambda r: abs(Decimal(r["delta_m"])))
        self.assertEqual((int(peak["seq"]), int(peak["frame"]), Decimal(peak["delta_m"])), (19, frame, Decimal(shift)))
    drift = {key: r for key, r in self.frames.items() if r["drift"] == "True"}
    self.assertEqual(set(drift), {(19, 350, "patch", 4)} | {(19, 750, "patch", i) for i in (2, 3, 4)})
    self.assertTrue(all(r["both"] == r["ref_both"] == "False" for r in drift.values()))
