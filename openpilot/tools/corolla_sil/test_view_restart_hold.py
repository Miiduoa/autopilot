"""The offline invalid-receipt overlay must never extend a normal empty capture."""
from itertools import product
import unittest

from openpilot.tools.corolla_sil import view_restart_hold as vrh
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


class TestSignals(unittest.TestCase):
  def test_heartbeat_and_boxes_are_independent(self):
    empty, ok = vrh.setup("empty", 159)
    missing, outage = vrh.setup("flag", 159)
    silent, short = vrh.setup("silent", 159)
    lost, long = vrh.setup("held", 159)
    self.assertEqual(empty, missing)
    self.assertEqual(ok, ())
    self.assertEqual(short, outage)
    self.assertEqual(outage, tuple(range(30, 70)))
    self.assertEqual(silent, lost)
    self.assertEqual(long, lost)

  def test_retains_only_last_chosen_during_explicit_loss(self):
    hold = vrh.AtRest()
    self.assertEqual(hold.apply((1., 4., 5.), 2., False), (1., 4., 5.))
    self.assertEqual(hold.apply((1., 4., 5.), 2., True), (1., 4., 5.))
    self.assertEqual(hold.apply((), 2., True), (4.,))
    self.assertEqual(hold.apply((), 2., False), ())
    self.assertEqual(hold.apply((), 2., True), ())

  def test_motion_and_no_previous_target_exclude_overlay(self):
    hold = vrh.AtRest()
    self.assertEqual(hold.apply((), 2., True), ())
    hold.apply((4.,), 2., False)
    self.assertEqual(hold.apply((), 2.01, True), ())
    self.assertEqual(hold.apply((), 2.01, True), ())
    hold.apply((4.,), 2.1, False)
    hold.apply((), 2.1, True)
    self.assertEqual(hold.apply((), 2.100001, True), ())
    hold.apply((2.,), 2.2, False)
    self.assertEqual(hold.apply((), 2.2, True), ())


class TestEvidence(unittest.TestCase):
  def setUp(self):
    rows = read("view_restart_hold")
    self.by = {(r["mode"], r["pose"]): r for r in rows}
    self.assertEqual(len(rows), 8)
    self.assertEqual(set(self.by), set(product(vrh.MODES, ("integrated", "gps"))))

  def test_anonymous_reference_matches_full_study(self):
    for pose in ("integrated", "gps"):
      baseline, = (r for r in read("view_restart") if r["pose"] == pose and r["run"] == "107" and r["arm"] == "drop40")
      data = self.by["empty", pose]
      self.assertFalse(data["status_loss_s"] or data["hold_s"])
      for field in ("stop_s", "travel_m", "restarts", "contact_s", "contact_ids", "impact_kph", "end_s"):
        self.assertEqual(data[field], baseline[field])
      self.assertEqual(data["starts_s"].split("|")[0], baseline["launch_s"])

  def test_every_held_tick_is_stationary_and_invalid(self):
    detail = read("view_restart_trace")
    for mode in vrh.MODES:
      rows = [r for r in detail if r["mode"] == mode]
      a, b = self.by[mode, "integrated"], self.by[mode, "gps"]
      limit = min(float(a["end_s"]), float(b["end_s"]))
      self.assertTrue(all(float(r["time_s"]) <= limit for r in rows))
      self.assertEqual(rows[0]["transition"], "stop")
      self.assertEqual(rows[0]["time_s"], a["stop_s"])
      self.assertLess(limit-float(rows[-1]["time_s"]), .10001)
      times = [float(r["time_s"]) for r in rows]
      self.assertEqual(times, sorted(set(times)))
      for r in rows:
        if r["selected_m"] != r["raw_m"]:
          self.assertFalse(r["raw_m"])
          self.assertEqual(r["invalid"], "True")
          self.assertEqual(float(r["speed_kph"]), 0.)
          self.assertGreater(float(r["selected_m"]), 0.)
        if r["invalid"] == "True":
          self.assertFalse(float(r["reports"] or "0"))
        if r["transition"] == "go":
          self.assertEqual(r["invalid"], "False")
      if mode != "empty":
        self.assertEqual((a["status_loss_s"], a["hold_s"]), ("3.5", "4.7"))

  def test_camera_recovery_does_not_certify_clear_road(self):
    for pose in ("integrated", "gps"):
      nominal, fault, silent, held = (self.by[mode, pose] for mode in vrh.MODES)
      self.assertEqual((nominal["starts_s"], nominal["people"], nominal["contact_ids"]), ("5.94|11.88", "85|-", "83"))
      self.assertEqual((fault["recovery_s"], fault["last_hold_s"], fault["followup_s"]), ("7.5", "7.45", "8.3"))
      self.assertFalse(fault["lag_s"] or fault["contact_s"])
      self.assertFalse(held["recovery_s"] or held["contact_s"])
      self.assertEqual(fault["travel_m"], held["travel_m"])
      self.assertEqual(fault["terminal_stop"], "True")
      self.assertEqual(silent["recovery_s"], fault["recovery_s"])
      self.assertAlmostEqual(float(silent["lag_s"]), float(silent["starts_s"])-float(silent["recovery_s"]))
      self.assertEqual(silent["people"], "-")
    self.assertFalse(self.by["silent", "integrated"]["contact_ids"])
    self.assertEqual(self.by["silent", "gps"]["contact_ids"], "83")
    self.assertGreater(float(self.by["silent", "gps"]["impact_kph"]), 17.)
