"""Audit paired 20 Hz predictions and the distinct 10 Hz source frames using only the saved CSV."""
from collections import Counter
from decimal import Decimal
import unittest

from openpilot.tools.corolla_sil.test_moving_replay_evidence import read

WINDOWS = {(15, start) for start in (30, 110, 190, 270, 350)} | {(19, start) for start in (155, 350, 580, 750, 900)}
ARMS = ("clean", "black", "freeze", "no_wide", "reset")
UNIT = Decimal(".00001")


class TestRoadDropoutEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.rows = read("road_dropout")
    cls.ticks = {(int(r["seq"]), int(r["onset"]), r["arm"], int(r["tick"])): r for r in cls.rows}
    cls.frames = {(seq, onset, arm, t // 2): r for (seq, onset, arm, t), r in cls.ticks.items() if t % 2 == 0}

  def test_clock_windows_and_duplicate_presentations(self):
    expected = {(seq, start, arm, t) for seq, start in WINDOWS for arm in ARMS for t in range(10 if arm == "reset" else 0, 40)}
    self.assertEqual(len(self.rows), 1900)
    self.assertEqual(len(self.ticks), len(self.rows))
    self.assertEqual(set(self.ticks), expected)
    self.assertEqual(len(self.frames), 950)
    self.assertEqual(len({(seq, t) for seq, start in WINDOWS for t in range(start - 20, start + 20)}), 400)
    self.assertEqual(len({(seq, int(r["source_frame"])) for (seq, _, _, _), r in self.frames.items()}), 200)
    for (seq, start, arm, i), r in self.frames.items():
      self.assertEqual(int(r["source_frame"]), start + i)
      # For this recording the paired predictions agree to CSV precision, even after a reset.
      self.assertEqual(self.ticks[seq, start, arm, 2 * i + 1], {**r, "tick": str(2 * i + 1)})
    counts = Counter((arm, i < 5) for _, _, arm, i in self.frames)
    self.assertEqual(counts, {(arm, False): 150 for arm in ARMS} | {(arm, True): 50 for arm in ARMS if arm != "reset"})

  def test_same_tick_reference_and_numeric_precision(self):
    for (seq, start, arm, tick), r in self.ticks.items():
      ref = self.ticks[seq, start, "clean", tick]
      self.assertEqual(r["initial_kph"], self.ticks[seq, start, "clean", 0]["initial_kph"])
      self.assertEqual(r["ref_both"], ref["both"])
      for field in ("initial_kph", "center_m", "width_m", "p_min", "delta_m", "delta_width_m"):
        value = Decimal(r[field])
        self.assertTrue(value.is_finite())
        self.assertEqual(value, value.quantize(UNIT))
      self.assertGreaterEqual(Decimal(r["initial_kph"]), 0)
      self.assertGreater(Decimal(r["width_m"]), 0)
      self.assertTrue(0 <= Decimal(r["p_min"]) <= 1)
      for column, delta in (("center_m", "delta_m"), ("width_m", "delta_width_m")):
        # The two estimates and their difference were rounded independently.
        error = Decimal(r[column]) - Decimal(ref[column]) - Decimal(r[delta])
        self.assertLessEqual(abs(error), 0 if arm == "clean" else UNIT)
      for field, label in (("p_min", "both"), ("delta_m", "drift")):
        margin = abs(Decimal(r[field])) - Decimal(".5")
        self.assertGreater(abs(margin), UNIT / 2)
        self.assertEqual(r[label], str(margin >= 0))

  def test_input_health_and_near_stop_windows(self):
    faults = {"freeze": "repeat", "black": "flat", "no_wide": "flat"}
    for (_, _, arm, i), r in self.frames.items():
      self.assertEqual(r["prior_flagged"], "0")
      self.assertEqual(r["health"], faults.get(arm, "ok") if i < 5 else "ok")
    near = {(seq, start) for (seq, start, _, _), r in self.frames.items() if float(r["initial_kph"]) < .36}
    self.assertEqual(near, {(15, start) for start in (110, 190, 270, 350)})

  def test_confident_black_frames_and_post_fault_loss(self):
    # Only one clean clip has both ego lane probabilities >= .5. The clean stream is a reference, not a label.
    confident = {key for key, r in self.frames.items() if r["both"] == "True"}
    expected = {(15, 30, arm, i) for arm in ("clean", "no_wide") for i in range(20)}
    expected.update((seq, start, "black", i) for seq, start in ((15, 30), (19, 155), (19, 750)) for i in (0, 1))
    expected.update((15, 30, "black", i) for i in range(5, 20))
    expected.update((15, 30, "freeze", i) for i in range(5))
    # A frozen input and a cold restart each miss the first two restored source frames.
    expected.update((15, 30, arm, i) for arm in ("freeze", "reset") for i in range(7, 20))
    self.assertEqual(confident, expected)
    self.assertEqual(sum(self.frames[k]["ref_both"] == "False" for k in confident), 4)

  def test_low_confidence_drift_can_outlast_the_fault(self):
    drift = {key: r for key, r in self.frames.items() if r["drift"] == "True"}
    expected = {(19, 750, "black", i) for i in (4, 5, 6)} | {(19, 750, "freeze", i) for i in (3, 4)}
    expected.update({(19, 350, "freeze", 6), (19, 750, "reset", 5), (19, 750, "reset", 6)})
    self.assertEqual(set(drift), expected)
    self.assertTrue(all(r["both"] == r["ref_both"] == "False" for r in drift.values()))
    self.assertEqual(Counter(r["health"] for r in drift.values()), {"flat": 1, "repeat": 2, "ok": 5})
    worst = max(drift, key=lambda k: abs(float(drift[k]["delta_m"])))
    self.assertEqual(worst, (19, 750, "reset", 6))
    self.assertEqual(Decimal(drift[worst]["delta_m"]), Decimal("-1.06064"))
