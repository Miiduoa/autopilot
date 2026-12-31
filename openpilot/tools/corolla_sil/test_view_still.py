"""Boundary and evidence tests for the desktop stationarity experiment."""
from dataclasses import replace
from itertools import product
import unittest

from openpilot.tools.corolla_sil import view_still as still, view_still_micro as micro
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


def decisions(positions, *, fault=None, good=(), raw=None):
  guard = still.Verified()
  choices = []
  for t, x in enumerate(positions):
    for i in range(guard.samples, 5*t+1):
      w = still.Wheel(i, 0., True, True)
      guard.observe(fault(w) if fault else w)
    ordinary = ((6.,) if t == 0 else ()) if raw is None else raw[t]
    choices.append(guard.apply(ordinary, x, t >= 2 and t//2 not in good))
  return choices


class TestAuthorization(unittest.TestCase):
  def test_position_must_return_and_stabilize_within_six_ticks(self):
    for count in (1, 4, 5, 6):
      choices = decisions([2.]*4+[2.001]*count+[2.]*3)
      self.assertEqual(choices[3], (6.,))
      self.assertFalse(any(choices[4:5+count]))
      self.assertEqual(choices[-1], (6.,) if count <= 4 else ())
    self.assertFalse(any(decisions([2.]*4+[2.001]*8)[4:]))

  def test_reject_bad_or_missing_wheels_even_between_decisions(self):
    for bad in (None, still.Wheel(18, .001, True, True), still.Wheel(18, 0., False, True),
                still.Wheel(17, 0., True, True), still.Wheel(18, 0., True, False)):
      def fault(w, bad=bad):
        return bad if w.stamp == 18 else w
      choices = decisions([2.]*10, fault=fault)
      self.assertEqual(choices[3], (6.,))
      self.assertFalse(any(choices[4:]))

  def test_fault_before_ordinary_line_expires(self):
    for last in (10, 11):
      def fault(w, last=last):
        return replace(w, stopped=False) if w.stamp < last else w
      raw = [(), (), (6.,), (), ()]
      self.assertEqual(decisions([2.]*5, fault=fault, raw=raw)[3], (6.,) if last == 10 else ())

  def test_recovery_status_and_raw_priority(self):
    for good in ((2,), (2, 3)):
      restored = decisions([2.]*4+[2.001]+[2.]*5, good=good)
      self.assertEqual(restored[-1], () if len(good) == 2 else (6.,))
    ordinary = [(6.,), (), (), (5., 7.), ()]
    self.assertEqual(decisions([2.]*5, raw=ordinary)[3:], [(5., 7.), (5.,)])

  def test_invalid_clocks_and_fixtures(self):
    for x in (-1., float("nan"), float("inf")):
      with self.assertRaises(ValueError):
        decisions([x])
    guard = still.Verified()
    with self.assertRaises(ValueError):
      guard.apply((), 2., False)
    image = next(still.cases()).image
    for fault, lag, bias in (("latent", 0, 0), ("none", -1, 0), ("none", 0, True), ("status", 1, 0)):
      with self.assertRaises(ValueError):
        still.Test("invalid", image, bias=bias, lag=lag, fault=fault)


class TestMotionBench(unittest.TestCase):
  def test_actual_toyota_parser_reproduces_micro_table(self):
    for expected, replay in zip(read("view_still_micro"), micro.run(), strict=True):
      self.assertEqual(expected.keys(), replay.keys())
      for key, value in replay.items():
        if isinstance(value, float):
          self.assertAlmostEqual(float(expected[key]), value, delta=5.01e-6)
        else:
          self.assertEqual(expected[key], "" if value is None else str(value))

  def test_no_future_sample_on_lag_or_freeze(self):
    for motion in micro.motions():
      history = []
      for i in range(motion.begin+101):
        history.append(still.Wheel(i, float(i), False, True))
        observed = motion.monitor(i, history)
        self.assertLessEqual(observed.speed, i)
        if i <= motion.begin or motion.fault == "clean":
          self.assertEqual(observed, history[-1])
        elif motion.fault == "frozen":
          self.assertEqual((observed.speed, observed.stamp), (40., i))
        else:
          self.assertEqual((observed.speed, observed.stamp), (i-8, i if motion.fault == "retimed" else i-8))
    with self.assertRaises(ValueError):
      micro.Motion("invalid", 10., "roll", "retimed")

  def test_two_moving_slots_between_decisions(self):
    motion = micro.Motion("tap", 50., phase="tap")
    self.assertEqual([motion.position(i) for i in (40, 41, 42, 43)], [0., .5, 1., 1.])
    self.assertEqual(motion.readout(40), motion.readout(45))
    packets = [still.Wheel(i, 0., True, True) for i in range(141)]
    for i in (41, 42):
      packets[i] = still.Wheel(i, .05, False, True)
    old, new = micro.evaluate(motion, packets)
    self.assertEqual((old["false_still"], new["false_still"]), (1, 0))
    with self.assertRaises(ValueError):
      list(micro.evaluate(motion, packets[:-1]))

  def test_can_quantization_and_velocity_controls(self):
    rows = read("view_still_micro")
    by = {(r["motion"], r["policy"]): r for r in rows}
    self.assertEqual(len(by), len(rows))
    self.assertEqual(set(by), set(product((m.name for m in micro.motions()), ("pending", "verified"))))
    for key, row in by.items():
      self.assertLessEqual(int(row["false_still"]), min(int(row["held"]), int(row["moved"])))
      self.assertEqual(bool(row["first_error_s"]), int(row["false_still"]) > 0)
      self.assertEqual(bool(row["last_error_s"]), int(row["false_still"]) > 0)
      self.assertEqual(row["ticks"], "19" if row["phase"] == "roll" else "20")
      self.assertEqual(row["before"], "" if row["phase"] == "roll" else "True")
      if int(row["held"]) == 0:
        self.assertFalse(row["at_last_mm"])
      if key[0] in ("start0", "roll0"):
        self.assertEqual(row["held"], row["ticks"])
      if key[0] in ("roll1.38", "start1.38"):
        self.assertEqual((row["wheel_mm_s"], row["false_still"]), ("0.0", row["ticks"]))
      if key[0] in ("roll1.39", "start1.39"):
        self.assertEqual((row["wheel_mm_s"], row["false_still"]), ("2.77778", row["ticks"] if key[1] == "pending" else "0"))
    for name, expected in (("tap_clean", "0"), ("tap_retimed", "1"), ("start_delayed", "0"),
                           ("start_retimed", "1"), ("start_frozen", "4"), ("exact", "0")):
      self.assertEqual(by[name, "verified"]["false_still"], expected)


class TestClosedLoop(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    rows = read("view_still")
    cls.by = {(r["test"], r["policy"], r["pose"]): r for r in rows}
    assert len(rows) == len(cls.by) == 72

  def test_complete_grid_and_unchanged_controls(self):
    cases = {t.name: t for t in still.cases()}
    self.assertEqual(set(self.by), set(product(cases, ("pending", "verified"), ("integrated", "gps"))))
    self.assertEqual(len({(t.image, t.bias) for t in cases.values()}), 11)
    prior = {(r["pattern"], r["pose"]): r for r in read("view_onset") if r["policy"] == "pending"}
    for (test, policy, pose), row in self.by.items():
      p = cases[test]
      self.assertEqual((row["run"], row["pattern"], row["stop_s"]), ("107", p.image.name, "2.93"))
      self.assertEqual((row["wheel_fault"], int(row["bias_ticks"]), int(row["lag_ms"])), (p.fault, p.bias, p.lag*10))
      if policy == "pending":
        self.assertFalse(row["zero_s"])
        if not p.bias:
          reference = prior[p.image.name, pose]
          for key, value in reference.items():
            if key != "first_diff_s":
              self.assertEqual(row[key], value, (test, key))
      else:
        self.assertEqual(float(row["zero_s"]), (293+p.lag)/100.)
        self.assertEqual(row["first_diff_s"], self.by[test, "pending", pose]["first_diff_s"])

  def test_censoring_and_causality(self):
    for row in self.by.values():
      end = float(row["end_s"])
      if row["contact_s"]:
        self.assertEqual(row["contact_s"], row["end_s"])
        self.assertTrue(row["contact_ids"])
      for key in ("first_diff_s", "hold_s", "last_hold_s", "source_s", "zero_s", "positive_s", "launch_s", "back_s"):
        if row[key]:
          self.assertLessEqual(float(row[key]), end)
      if row["hold_s"]:
        self.assertLess(float(row["last_raw_s"]), float(row["hold_s"]))
        self.assertLessEqual(float(row["source_s"])+.5, float(row["last_raw_s"])+1e-10)
        if row["policy"] == "verified":
          self.assertLessEqual(float(row["zero_s"]), float(row["last_raw_s"]))
      self.assertEqual(row["restarts"] != "0", bool(row["launch_s"]))

  def test_position_glitch_window(self):
    for test, restored in (("pulse", "5.1"), ("bias4", "5.25")):
      for pose in ("integrated", "gps"):
        old, new = [self.by[test, p, pose] for p in ("pending", "verified")]
        self.assertEqual((old["launch_s"], old["people"]), ("6.23", "85"))
        self.assertEqual((new["loss_s"], new["back_s"], new["first_diff_s"]), ("5.0", restored, restored))
        self.assertEqual((new["launch_s"], new["travel_m"], new["contact_s"]), ("", "0.0", ""))
    for test in ("double", "bias5", "alternating", "on21", "good2"):
      old, new = [self.by[test, p, "integrated"] for p in ("pending", "verified")]
      self.assertFalse(new["first_diff_s"])
      self.assertTrue(old["launch_s"])
      self.assertEqual(old["launch_s"], new["launch_s"])

  def test_wheel_single_sample_regressions(self):
    for name in ("missing", "stale", "motion", "status"):
      for pose in ("integrated", "gps"):
        old, new = [self.by[name, p, pose] for p in ("pending", "verified")]
        self.assertFalse(old["launch_s"])
        self.assertEqual((new["first_diff_s"], new["loss_s"], new["positive_s"]), ("5.05", "5.05", "5.22"))
        self.assertEqual((new["launch_s"], new["people"], new["travel_m"], new["contact_s"]), ("6.26", "85", "3.94839", ""))
    self.assertEqual(self.by["bias4", "verified", "integrated"]["positive_s"], "5.19")

  def test_two_and_three_slot_lag_at_earliest_usable_stop(self):
    prior = {(r["pattern"], r["pose"]): r for r in read("view_onset") if r["policy"] == "original"}
    for pose in ("integrated", "gps"):
      small, large = [self.by[key, "verified", pose] for key in ("lag2", "lag3")]
      self.assertEqual((small["zero_s"], small["last_raw_s"], small["hold_s"]), ("2.95", "2.95", "3.0"))
      self.assertFalse(small["launch_s"])
      self.assertEqual((large["zero_s"], large["first_diff_s"], large["launch_s"]), ("2.96", "3.0", "4.43"))
      for key in ("people", "restarts", "travel_m", "contact_s", "contact_ids", "impact_kph"):
        self.assertEqual(large[key], prior["on22", pose][key])

  def test_direction_of_contact_count_depends_on_reconstruction(self):
    for policy, launches, integral, gps in (("pending", 7, 6, 2), ("verified", 10, 5, 3)):
      for pose, contacts in (("integrated", integral), ("gps", gps)):
        rows = [r for (_, arm, method), r in self.by.items() if arm == policy and method == pose]
        self.assertEqual(sum(bool(r["launch_s"]) for r in rows), launches)
        self.assertEqual(sum(bool(r["contact_s"]) for r in rows), contacts)
