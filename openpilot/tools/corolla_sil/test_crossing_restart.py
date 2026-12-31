"""Desktop-only launch interlock tests. Use observed speed, never simulated truth, to request a hold."""
from types import SimpleNamespace
import unittest

import numpy as np

from openpilot.tools.corolla_sil import crossing_restart as study


def stream(code):
  return np.array(list(code)) == "1"


def reported(speed, enabled):
  return SimpleNamespace(cols={"vEgo": np.repeat(speed, 10), "enabled": np.repeat(enabled, 10)})


class TestAdvisory(unittest.TestCase):
  def test_low_speed_only_after_three_enabled_observations(self):
    flags = stream("11101111")
    base = reported([0., 0., 0., 0., .101, .1, -.1, 0.], stream("01111111"))
    self.assertEqual(study.park(flags, base), 7)
    base.cols["enabled"][50] = False
    self.assertIsNone(study.park(flags, base))
    base.cols["vEgo"][0] = np.nan
    with self.assertRaises(ValueError):
      study.park(flags, base)

  def test_raw_evidence_not_repeats(self):
    held = stream("1111111111110")
    for code, times in (("1000000000000", []), ("1100000000100", []), ("1100000001000", [9])):
      with self.subTest(code=code):
        gate, events = study.confirmed(held, stream(code))
        self.assertEqual(events, times)
        self.assertEqual(gate[-1], bool(times))
    np.testing.assert_array_equal(held, stream("1111111111110"))

  def test_expiry_breaks_clear_streak_and_can_rearm(self):
    raw = stream("1110000000111000000")
    held = stream("1111100000111110000")
    clear = stream("0001110111000111111")
    gate, events = study.confirmed(held, raw, clear)
    self.assertEqual(events, [2, 9, 12, 17])
    np.testing.assert_array_equal(gate, stream("1111111110111111100"))
    for n in range(1, len(raw)+1):
      prefix, evt = study.confirmed(held[:n], raw[:n], clear[:n])
      np.testing.assert_array_equal(prefix, gate[:n])
      self.assertEqual(evt, [i for i in events if i < n])

  def test_smallest_valid_clear_run(self):
    raw = stream("111000000000")
    held = stream("111111111000")
    for offset in (0, 6, 7, -1):
      stamps = np.arange(len(raw))-offset
      gate, _ = study.confirmed(held, raw, ~raw, stamps=stamps)
      self.assertEqual(gate[-1], offset not in (0, 6))
    for values in ((3, 3, 3), (7, 6, 8), (3, 5, 6), (-1, 0, 1)):
      stamps[-3:] = values
      gate, _ = study.confirmed(held, raw, ~raw, stamps=stamps)
      self.assertTrue(gate.all())

  def test_invalid_flags_fail(self):
    with self.assertRaises(ValueError):
      study.confirmed(stream("100"), stream("111"))
    with self.assertRaises(ValueError):
      study.confirmed(stream("111"), stream("111"), required=0)
    with self.assertRaises(ValueError):
      study.confirmed(stream("111"), stream("111"), stream("01"))
    with self.assertRaises(ValueError):
      study.confirmed(stream("111"), np.array([1, 1, 1]))

  def test_truth_edge_counts_and_after_edge_does_not(self):
    gt = study.step_aside(6.)
    t = np.arange(1301)/100.
    for touch in (5.999, 6., 6.001):
      x = t*study.LINE/touch
      cols = {"x": x, "v_true": np.full_like(t, x[-1]/13.), "a_true": t*0.}
      result = study.moving_replay.Result("lateral", t, cols, [], False, 0., 0., None, 0., 0., 0, [], False, 0, 0)
      s = study.moving_replay.score(gt, result, -study.moving_replay.BUMPER)
      self.assertEqual(s["contact"], touch <= 6.)
      if s["contact"]:
        self.assertAlmostEqual(s["contact_s"], touch)

  def test_fault_family(self):
    case = study.Case(*study.TARGET, 5, "nominal", 20)
    raw = np.arange(study.N) < 3
    events = {rule: evt for _, rule, _, evt in study.inject(case, raw, raw)}
    for name in ("single", "twice", "repeat", "stale", "burst_strict"):
      self.assertEqual(events[name], [2])
    self.assertEqual(events["burst"], [2, 67])
    self.assertEqual(events["late"], [2, 87])
    self.assertEqual(events["six_strict"], [2, 70])
