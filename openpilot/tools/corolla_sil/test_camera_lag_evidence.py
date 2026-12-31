"""Audit the camera-lag CSVs on the 10 Hz source clock using only standard Python."""
from collections import Counter
from itertools import product
import math
import unittest

from openpilot.tools.corolla_sil.test_moving_replay_evidence import read
from openpilot.tools.corolla_sil.test_road_dropout_evidence import WINDOWS

EXTRA = {(16, s) for s in (30, 90, 150)} | {(17, s) for s in (30, 75, 120)}
LENGTHS = {15: 376, 16: 209, 17: 145, 19: 1059}
NEAR = {15: 285, 16: 196, 17: 132, 19: 120}
FLAGS = ("False", "True")
LAGS = {"clean": 0, "both3": 0, "wide3": -3, "delay3": 3, "delay1": 1}
ARMS = (*LAGS, "noise2", "noise4")


def trace(arm: str) -> tuple[str, str]:
  """Independent synthetic reference: every clean frame differs by 12 luma units.

  Replay one scalar per camera with the worst allowed perturbation on the
  delayed narrow sample. Test either lens within two units of a recent frame.
  """
  left = {"delay3": 3, "delay1": 1, "both3": 3, "noise2": 3, "noise4": 3}.get(arm, 0)
  right = 3 if arm in ("wide3", "both3") else 0
  noise = {"noise2": 2, "noise4": 4}.get(arm, 0)
  values = [(12 * i, 12 * i) for i in range(4)]
  repeats = recent = ""
  for i in range(4, 19):
    pair = (12 * (i - left) + noise, 12 * (i - right)) if i < 9 else (12 * i, 12 * i)
    distance = next((j for j in range(1, 5) if any(abs(pair[k] - values[-j][k]) <= 2 for k in (0, 1))), 0)
    values.append(pair)
    repeats += str(distance)
    recent += str(int(any(d != "0" for d in repeats[-3:])))
  return repeats, recent


class TestCameraLagEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.clips = read("camera_bursts")
    cls.streams = read("camera_lag")
    cls.bursts = {(int(r["seq"]), int(r["onset"]), r["stereo"], r["arm"], r["phase"]): r for r in cls.clips}
    cls.runs = {(int(r["seq"]), r["stereo"], r["arm"], r["near_stop"]): r for r in cls.streams}
    cls.health = read("road_health")

  def test_complete_grid_and_source_clock(self):
    self.assertEqual(len(self.clips), 448)
    self.assertEqual(set(self.bursts), {(*w, lens, arm, phase) for w, lens, arm, phase in product(WINDOWS | EXTRA, FLAGS, ARMS, ("fault", "recovery"))})
    self.assertEqual(len(self.streams), 80)
    self.assertEqual(set(self.runs), set(product(LENGTHS, FLAGS, LAGS, FLAGS)))
    speeds = {}
    for (seq, onset, _, _, phase), r in self.bursts.items():
      self.assertTrue(20 <= onset <= LENGTHS[seq] - 15)
      speed = float(r["initial_mps"])
      self.assertTrue(math.isfinite(speed) and speed >= 0.)
      self.assertEqual(speeds.setdefault((seq, onset), speed), speed)
      n = 5 if phase == "fault" else 10
      values = list(map(int, r["lag_alert"].split()))
      self.assertEqual((len(values), len(r["repeat"]), len(r["recent"])), (n, n, n))
      self.assertTrue(all(-4 <= v <= 4 for v in values))
    self.assertEqual({k for k, speed in speeds.items() if speed < .1}, EXTRA | {(15, t) for t in (110, 190, 270, 350)})

  def test_recurrence_threshold_and_hold_against_synthetic_history(self):
    for (seq, onset), stereo, arm in product(WINDOWS | EXTRA, FLAGS, ARMS):
      fault, recovery = (self.bursts[seq, onset, stereo, arm, phase] for phase in ("fault", "recovery"))
      actual = tuple(fault[k] + recovery[k] for k in ("repeat", "recent"))
      self.assertEqual(actual, trace(arm), (seq, onset, stereo, arm))

  def test_original_ten_delay_windows_vs_previous_single_step_screen(self):
    previous = [r for r in self.health if r["arm"] == "delay3" and int(r["step"]) < 5]
    self.assertEqual(len(previous), 50)
    self.assertEqual({(int(r["seq"]), int(r["onset"]), int(r["step"])) for r in previous}, {(*w, t) for w in WINDOWS for t in range(5)})
    matches, held = 0, 0
    for r in previous:
      seq, onset, t = (int(r[k]) for k in ("seq", "onset", "step"))
      self.assertEqual(int(r["frame"]), onset + t)
      for limit in (1, 2, 4):
        hit = r["exact"] != "ok" or int(r["min_span"]) <= 8 or int(r["min_change"]) <= limit
        self.assertEqual(r[f"limit_{limit}"], str(hit))
        self.assertFalse(hit)
      # Both original views were derived from the left image.
      current = self.bursts[seq, onset, "False", "delay3", "fault"]
      if t == 0:
        self.assertEqual(r["speed_mps"], current["initial_mps"])
      matches += int(current["repeat"][t] == "3")
      held += int(current["recent"][t])
    self.assertEqual((matches, held), (30, 50))

  def test_burst_directions_and_late_alerts_do_not_count_as_timely(self):
    for stereo, expected in (("False", (3, 1, 17)), ("True", (11, 5, 18))):
      fault, recovery = ([list(map(int, self.bursts[s, t, stereo, "delay3", phase]["lag_alert"].split())) for s, t in WINDOWS]
                         for phase in ("fault", "recovery"))
      counts = Counter(v for values in fault for v in values)
      self.assertEqual(counts.total(), 50)
      self.assertEqual(counts[3], 0)
      self.assertEqual((50 - counts[0], sum(any(values) for values in fault), sum(bool(v) for values in recovery for v in values)), expected)
    self.assertEqual(self.bursts[15, 190, "False", "delay3", "fault"]["lag_alert"], "0 0 -4 -3 -4")
    self.assertEqual(self.bursts[15, 190, "False", "wide3", "fault"]["lag_alert"], "0 0 4 3 4")
    self.assertEqual(self.bursts[16, 30, "True", "clean", "fault"]["lag_alert"], "-4 -4 -4 -4 -4")
    self.assertEqual(self.bursts[16, 30, "True", "delay3", "fault"]["lag_alert"], "-4 -4 -4 -4 0")

  def test_warmup_near_stop_and_alert_denominators(self):
    # Three discarded inputs, then eleven images for ten consecutive changes.
    speed = {(int(r["seq"]), int(r["frame"])): float(r["speed_mps"]) for r in self.health if r["arm"] == "clean"}
    motion = {int(r["seq"]): r for r in read("motion")}
    for seq, length in LENGTHS.items():
      self.assertEqual(int(motion[seq]["frames"]), length)
      if seq in (15, 19):
        early = sum(speed[seq, t] < .1 for t in range(13))
        self.assertEqual(sum(speed[seq, t] < .1 for t in range(13, length)), NEAR[seq])
      else:
        self.assertLess(float(motion[seq]["speed_max_mps"]), .1)
        early = 13
      self.assertEqual(int(motion[seq]["speed_lt_0p1_frames"]) - early, NEAR[seq])
    for (seq, _, arm, still), r in self.runs.items():
      n, alerts, correct = (int(r[k]) for k in ("frames", "alerts", "correct_lag"))
      self.assertEqual(n, NEAR[seq] if still == "True" else LENGTHS[seq] - 13 - NEAR[seq])
      self.assertEqual((r["repeats"], r["recent"]), ("0", "0"))
      self.assertTrue(0 <= correct <= alerts <= n)
      if not LAGS[arm]:
        self.assertEqual(correct, 0)
      self.assertEqual(bool(r["largest_gain"]), n > 0)
      if n:
        self.assertTrue(0. <= float(r["largest_gain"]) <= 2.)
      self.assertEqual(bool(r["first_alert"]), alerts > 0)
      if alerts:
        # Nonzero lag, score >= .60 and gain >= .15 are all required.
        # The aggregate CSV only preserves the largest gain, not per-tick scores.
        self.assertGreaterEqual(float(r["largest_gain"]), .15)
        t = int(r["first_alert"])
        self.assertTrue(13 <= t <= LENGTHS[seq] - alerts)
        if seq in (15, 19):
          self.assertEqual(speed[seq, t] < .1, still == "True")

  def test_real_stereo_counterexamples_and_exact_lag_counts(self):
    # (alerts, exact signed lag), moving first then near-stop. Aggregate counts
    # with the actual number of source frames, including the empty speed groups.
    expected = {
      "False": {"clean": ((0, 0), (0, 0)), "delay1": ((986, 986), (663, 663)), "delay3": ((1002, 1002), (728, 728)),
                "wide3": ((1002, 1002), (728, 728)), "both3": ((0, 0), (0, 0))},
      "True": {"clean": ((134, 0), (314, 0)), "delay1": ((392, 291), (287, 19)), "delay3": ((441, 365), (292, 36)),
               "wide3": ((477, 374), (204, 42)), "both3": ((135, 0), (316, 0))},
    }
    for stereo, arm, still in product(FLAGS, LAGS, FLAGS):
      group = [self.runs[seq, stereo, arm, still] for seq in LENGTHS]
      actual = tuple(sum(int(r[col]) for r in group) for col in ("frames", "alerts", "correct_lag"))
      denominator = 733 if still == "True" else 1004
      self.assertEqual(actual, (denominator, *expected[stereo][arm][int(still == "True")]))
    # The same stationary sequence can trigger many more spurious alerts
    # without an injected delay than correct three-frame detections with one.
    clean = self.runs[16, "True", "clean", "True"]
    delayed = self.runs[16, "True", "delay3", "True"]
    self.assertEqual((clean["alerts"], delayed["alerts"], delayed["correct_lag"]), ("109", "108", "13"))
    self.assertEqual(self.runs[17, "True", "delay3", "True"]["correct_lag"], "0")
