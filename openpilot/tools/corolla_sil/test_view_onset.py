"""Synthetic boundary tests and reproducibility checks for timing probes."""
from itertools import product
import unittest

from openpilot.tools.corolla_sil import view_onset as onset
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read
from openpilot.tools.corolla_sil.view_restart_hold import AtRest


class TestPolicy(unittest.TestCase):
  def test_distance_roundoff(self):
    self.assertEqual(str(onset.travel_m(-1e-13)), "0.0")
    with self.assertRaises(ValueError):
      onset.travel_m(-1.)

  def test_loss_preceding_a_complete_stop(self):
    old, new = AtRest(), onset.Pending()
    for guard in (old, new):
      guard.apply((12.,), 6., False)
      self.assertEqual(guard.apply((12.,), 6.1, True), (12.,))
      self.assertEqual(guard.apply((12.,), 6.2, True), (12.,))
    self.assertEqual(old.apply((), 6.2, True), ())
    self.assertEqual(new.apply((), 6.2, True), (12.,))

  def test_only_the_last_ordinary_choice_can_be_remembered(self):
    for elapsed in (1, 6, 7):
      guard = onset.Pending()
      guard.apply((2., 8., 10.), 5., False)
      for _ in range(elapsed-1):
        self.assertEqual(guard.apply((), 5., False), ())
      self.assertEqual(guard.apply((), 5., True), (8.,) if elapsed <= 6 else ())
      self.assertEqual(guard.apply((7., 14.), 5., True), (7., 14.))

  def test_no_rearm_after_position_change_or_passed_candidate(self):
    guard = onset.Pending()
    self.assertEqual(guard.apply((1.,), 5., False), (1.,))
    self.assertEqual(guard.apply((), 5., True), ())
    self.assertEqual(guard.apply((10.,), 5., True), (10.,))
    self.assertEqual(guard.apply((), 5., True), (10.,))
    self.assertEqual(guard.apply((), 5.001, True), ())
    self.assertEqual(guard.apply((), 5., True), ())
    self.assertEqual(guard.apply((), 5., True), ())

  def test_status_counts_distinct_receipts(self):
    guard = onset.Pending()
    raw = [(20.,), (20.,)]+[()]*11
    status = [False]*2+[True]*2+[False]*2+[True]*4+[False]*3
    observed = [guard.apply(row, 10., invalid) for row, invalid in zip(raw, status, strict=True)]
    self.assertEqual(observed, [(20.,)]*12+[()])

  def test_equal_rounded_positions_do_not_prove_standstill(self):
    # A counterexample with low positive speed and one-centimetre resolution.
    for guard in (AtRest(), onset.Pending()):
      x = [round(2. + t*.001, 2) for t in range(3)]
      self.assertEqual(x, [2.]*3)
      guard.apply((5.,), x[0], False)
      self.assertEqual(guard.apply((), x[1], True), (5.,))
      self.assertEqual(guard.apply((), x[2], True), (5.,))

  def test_camera_and_status_clocks(self):
    patterns = {p.name: p for p in onset.patterns()}
    self.assertEqual(len(patterns), 24)
    for name in ("late47", "late48", "good1", "pulse", "unmarked"):
      self.assertEqual(patterns[name].missing, tuple(range(30, 70)))
    self.assertEqual(patterns["good1"].flags, tuple(t for t in range(35, 75) if t != 50))
    self.assertEqual([patterns["good1"].observation(t, 1.)[1] for t in range(99, 103)], [True, False, False, True])
    self.assertEqual(patterns["pulse"].observation(100, 1.), (1.001, True))
    self.assertEqual(patterns["alternating"].observation(101, 1.), (.999, True))
    self.assertEqual(patterns["false1"].missing, ())
    for bad in ((1, 1), (-1,), (159,), (True,), (2, 1)):
      with self.assertRaises(ValueError):
        onset.Pattern("bad", bad, ())
      with self.assertRaises(ValueError):
        onset.Pattern("bad", (), bad)
    with self.assertRaises(ValueError):
      onset.Pattern("bad", (), (), "unknown")


class TestEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    rows = read("view_onset")
    cls.by = {(r["pattern"], r["policy"], r["pose"]): r for r in rows}
    assert len(rows) == len(cls.by) == 96

  def test_complete_grid_and_controls(self):
    conditions = {p.name: p for p in onset.patterns()}
    self.assertEqual(set(self.by), set(product(conditions, ("original", "pending"), ("integrated", "gps"))))
    prior = {(r["mode"], r["pose"]): r for r in read("view_restart_hold")}
    for (pattern, policy, pose), row in self.by.items():
      p = conditions[pattern]
      self.assertEqual(row["run"], "107")
      self.assertEqual((int(row["masked"]), int(row["invalid"])), (len(p.missing), len(p.flags)))
      if p.flags:
        self.assertEqual(float(row["status_s"]), p.flags[0]/10.)
      if p.missing:
        self.assertEqual(float(row["capture_loss_s"]), p.missing[0]/10.)
      if pattern in ("unmarked", "on30"):
        ref = prior["flag" if pattern == "on30" else "empty", pose]
        for key in ("hold_s", "last_hold_s", "travel_m", "restarts", "stop_s", "contact_s", "contact_ids", "impact_kph"):
          self.assertEqual(row[key], ref[key])
      if pattern == "normal":
        self.assertEqual(row["terminal_stop"], "True")
        self.assertFalse(row["first_diff_s"] or row["hold_s"])
      if policy == "original":
        self.assertEqual(int(row["held_good"]), 0)

  def test_contact_censoring_eligibility_and_measurement_age(self):
    for row in self.by.values():
      end = float(row["end_s"])
      for column in ("raw_loss_s", "hold_s", "last_hold_s", "last_raw_s", "source_s", "loss_s", "back_s", "stop_s",
                     "first_diff_s", "positive_s", "launch_s", "contact_s"):
        if row[column]:
          self.assertLessEqual(float(row[column]), end)
      if row["contact_s"]:
        self.assertEqual(row["contact_s"], row["end_s"])
        self.assertTrue(row["contact_ids"] and row["contact_type"] and row["impact_kph"])
        self.assertFalse(row["terminal_stop"])
      self.assertEqual(bool(row["hold_s"]), int(row["held_ticks"]) > 0)
      self.assertLessEqual(int(row["held_good"]), int(row["held_ticks"]))
      if row["hold_s"]:
        first = float(row["hold_s"])
        self.assertLessEqual(float(row["source_s"])+.5, float(row["last_raw_s"])+1e-9)
        self.assertLessEqual(float(row["stop_s"]), float(row["last_raw_s"]))
        self.assertLess(float(row["last_raw_s"]), first)
        self.assertLessEqual(float(row["status_s"]), first)
        self.assertLessEqual(first, float(row["last_hold_s"]))

  def test_aggregate_and_false_fault(self):
    for policy, launches, hits, gps in (("original", 15, 15, 12), ("pending", 9, 8, 7)):
      for pose, n in (("integrated", hits), ("gps", gps)):
        rows = [r for (_, p, m), r in self.by.items() if p == policy and m == pose]
        self.assertEqual(sum(bool(r["launch_s"]) for r in rows), launches)
        self.assertEqual(sum(bool(r["contact_s"]) for r in rows), n)
        for name in ("false1", "false10"):
          row = self.by[name, policy, pose]
          self.assertEqual((row["masked"], row["hold_s"], row["last_hold_s"]), ("0", "11.3", "11.35"))
          self.assertFalse(row["launch_s"])

  def test_already_failing_when_motion_ceases(self):
    for name in ("on20", "on21", "on22", "on23", "on24"):
      old, new = [self.by[name, policy, "integrated"] for policy in ("original", "pending")]
      self.assertEqual(old["stop_s"], new["stop_s"])
      self.assertLess(float(old["status_s"]), float(old["stop_s"]))
      self.assertFalse(old["hold_s"])
      self.assertEqual(old["contact_ids"], "84")
      if name in ("on20", "on21"):
        self.assertFalse(new["hold_s"])
        self.assertEqual(new["contact_s"], old["contact_s"])
      else:
        self.assertEqual(new["hold_s"], new["first_diff_s"])
        self.assertEqual(new["terminal_stop"], "True")
        self.assertFalse(new["launch_s"])
    earliest = self.by["on22", "pending", "integrated"]
    self.assertEqual((earliest["hold_s"], earliest["last_raw_s"]), ("3.0", "2.95"))

  def test_late_boundary_is_relative_to_selection_not_capture(self):
    for name, time in (("late46", 4.6), ("late47", 4.7), ("late48", 4.8), ("late49", 4.9), ("late50", 5.0)):
      for policy, last in (("original", 4.7), ("pending", 4.9)):
        r = self.by[name, policy, "integrated"]
        self.assertEqual(float(r["status_s"]), time)
        self.assertEqual(r["raw_loss_s"], "4.7")
        if time <= last:
          self.assertEqual(float(r["hold_s"]), max(4.7, time))
          self.assertEqual((r["last_raw_s"], r["source_s"]), ("4.65", "2.9"))
          self.assertEqual((r["terminal_stop"], r["launch_s"]), ("True", ""))
        else:
          self.assertEqual((r["hold_s"], r["launch_s"], r["contact_ids"]), ("", "5.94", "83"))

  def test_healthy_pulse_and_two_status_changes(self):
    for name in ("good1", "good2"):
      old, new = [self.by[name, policy, "integrated"] for policy in ("original", "pending")]
      self.assertEqual((old["loss_s"], old["launch_s"]), ("5.0", "6.23"))
      self.assertEqual((old["contact_ids"], old["impact_kph"]), ("83", "0.0"))
      self.assertEqual((new["first_diff_s"], new["held_good"]), ("5.0", "2"))
      if name == "good1":
        self.assertEqual((new["terminal_stop"], new["launch_s"]), ("True", ""))
      else:
        self.assertEqual((new["loss_s"], new["launch_s"]), ("5.1", "6.32"))
        self.assertLess(float(new["launch_s"]), 7.5)

  def test_displacement_precision_counterexamples(self):
    for policy in ("original", "pending"):
      pulse = self.by["pulse", policy, "integrated"]
      self.assertEqual((pulse["last_hold_s"], pulse["loss_s"], pulse["launch_s"]), ("4.95", "5.0", "6.23"))
      self.assertEqual(pulse["impact_kph"], "0.0")
      alternating = self.by["alternating", policy, "integrated"]
      self.assertFalse(alternating["hold_s"])
      reference = self.by["unmarked", policy, "integrated"]
      for key in ("loss_s", "launch_s", "travel_m", "contact_s", "contact_ids", "impact_kph"):
        self.assertEqual(alternating[key], reference[key])
