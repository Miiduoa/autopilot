"""Post-stop sensing checks. No camera, IPC or vehicle required."""
from dataclasses import dataclass
from itertools import product
from types import SimpleNamespace
import unittest

import numpy as np

from openpilot.tools.corolla_sil import view_restart as vr
from openpilot.tools.corolla_sil.moving_gate import Selection, Virtual
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


@dataclass(frozen=True)
class DummyWorld:
  camera: object
  actors: tuple


class TestTiming(unittest.TestCase):
  def test_stop_trigger_and_missing_window(self):
    world = DummyWorld(object(), (None,)*48)
    profile = vr.view_stream.Profile(True, 40)
    self.assertEqual(vr.onset(2.99, 48), 30)
    self.assertEqual(vr.onset(3., 48), 31)
    for stop in (None, -1., np.nan, 4.7):
      with self.assertRaises(ValueError):
        vr.onset(stop, 48)
    _, p = vr.perturb(world, profile, 30, "drop13")
    self.assertEqual(p.missing, tuple(range(30, 43)))
    self.assertEqual(vr.perturb(world, profile, 30, "out")[1].missing[-1], 47)
    self.assertEqual(profile.missing, ())
    for arm in ("drop20", "invalid"):
      with self.assertRaises(ValueError):
        vr.perturb(world, profile, 30, arm)

  def test_strict_switch_applies_only_at_and_after_trigger(self):
    mock = SimpleNamespace(observe=lambda _, __, pixels, fraction: (pixels, fraction))
    camera = vr.Strict(mock, 2)
    self.assertEqual([camera.observe(None, None, 40, .5) for _ in range(4)], [(40, .5), (40, .5), (40, 1.), (40, 1.)])

  def test_buffers_and_stationary_retention(self):
    for missing in (12, 13):
      depths = ((9.,),)*2 + ((),)*missing + ((9.,),)
      gate = Selection(Virtual(depths, False, stopped_hold=12, recheck=True))
      picked = [gate.at(t, 2.) for t in range(2*len(depths)-1)]
      self.assertTrue(all(picked[:28]))
      self.assertTrue(picked[-1])
      self.assertEqual([i for i, row in enumerate(picked) if not row], [28, 29] if missing == 13 else [])

  def test_timing_ignores_post_contact_frames_and_reports_in_transit(self):
    fake = SimpleNamespace(profile=SimpleNamespace(missing=(3, 4)), delay=2,
                           images=[SimpleNamespace(rendered=2, hidden=0, boxes=[0, 1])]*10,
                           points=[[0, 1]]*3 + [[], []] + [[0, 1]]*5, reports=[(12.,)]*10)
    self.assertEqual(vr.timing(fake, 3, 39)["dropped"], 1)
    self.assertIsNone(vr.timing(fake, 3, 49)["resume_s"])
    pending = vr.timing(fake, 3, 69)
    self.assertEqual(pending["resume_s"], .5)
    self.assertIsNone(pending["restored_report_s"])
    self.assertEqual((pending["masked_boxes"], pending["input_boxes"]), (4, 4))
    self.assertEqual(vr.timing(fake, 3, 70)["restored_report_s"], .7)

  def test_loss_and_first_motion_are_independent(self):
    speed = np.zeros(31)
    speed[[1, 13, 14, 29]] = .01
    decisions = [SimpleNamespace(line=x) for x in (12., 12., None, 12., 13., 14., 15.)]
    starts, launch, loss, back = vr.events(speed, decisions, 2, 30)
    np.testing.assert_array_equal(starts, [13, 29])
    self.assertEqual((launch, loss, back), (13, 10, 15))
    self.assertEqual(vr.events(speed, decisions, 2, 12)[1:], (None, 10, None))
    with self.assertRaises(ValueError):
      vr.events(speed, decisions, 1, 20)

  def test_occupied_without_interpolating_across_track_gaps(self):
    gt = np.zeros((7, 11))
    gt[:, [0, 1, 6, 8]] = [[0, 1, -2., 8.], [1, 1, 2., 8.], [0, 2, 0., 4.], [2, 2, 0., 4.],
                           [0, 3, 0., 3.], [0, 4, 1.2, 23.], [1, 4, 1.2, 23.]]
    front = np.full(21, 3.)
    self.assertEqual(vr.ahead(gt, 0, front), "2+4")
    self.assertEqual(vr.ahead(gt, 5, front), "1+4")
    self.assertEqual(vr.ahead(gt, 19, front), "-")
    self.assertIsNone(vr.ahead(gt, None, front))


class TestEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    rows = read("view_restart")
    cls.by = {(r["run"], r["profile"], r["arm"], r["pose"]): r for r in rows}
    assert len(rows) == len(cls.by) == 98

  def test_grid_and_observed_starts(self):
    prior = {(r["run"], r["profile"]): r for r in read("view_replay") if r["profile"].startswith("live")}
    poses = ("integrated", "gps")
    expected = set(product(vr.STOPS, ("live40",), vr.ARMS, poses))
    old = [(run, profile) for (run, profile), r in prior.items() if int(r["restarts"])]
    self.assertEqual(len(old), 9)
    self.assertEqual(set(self.by), expected | {(run, profile, "normal", pose) for run, profile in old for pose in poses})
    for (run, profile, arm, pose), r in self.by.items():
      ref = prior[run, profile]
      self.assertEqual(r["stop_s"], ref["stop_s"])
      self.assertEqual(int(r["start_frame"]), int(ref["start"])+round(10*float(r["start_s"])))
      self.assertTrue(0. < float(r["start_s"])-float(r["stop_s"]) <= .100001)
      if arm == "normal":
        pre = "gps_" if pose == "gps" else ""
        self.assertEqual(r["gap_m"], ref[pre+"gap_m"])
        self.assertEqual(r["contact_s"], ref[pre+"contact_s"])
        self.assertEqual(r["restarts"], ref["restarts"])
        if pose == "integrated":
          self.assertEqual(r["occupied_restarts"], ref["occupied_restarts"])

  def test_masks_and_delivery_causality(self):
    for (run, profile, arm, pose), row in self.by.items():
      delay = float(row["delay_s"])
      t0, end = float(row["start_s"]), float(row["end_s"])
      masked, dropped = int(row["masked"]), int(row["dropped"])
      self.assertEqual(dropped, min(masked, int(row["after_frames"])))
      if arm in ("normal", "strict"):
        self.assertEqual(masked, 0)
      if arm == "out":
        self.assertEqual(dropped, int(row["after_frames"]))
        self.assertEqual(int(row["input_boxes"]), 0)
      if arm.startswith("drop"):
        self.assertEqual(masked, int(arm[4:]))
      if row["first_change_s"]:
        self.assertGreaterEqual(float(row["first_change_s"])+1e-6, t0+delay)
      if row["resume_s"]:
        self.assertAlmostEqual(float(row["resume_s"]), t0+masked/10.)
      if row["restored_report_s"]:
        self.assertGreaterEqual(float(row["restored_report_s"])+1e-6, float(row["resume_s"])+delay)
      for k in ("first_change_s", "loss_s", "gas_s", "launch_s", "back_s", "restop_s", "resume_s", "restored_report_s"):
        if row[k]:
          self.assertTrue(float(row["stop_s"]) <= float(row[k]) <= end)
      self.assertLessEqual(float(row["rear_end_s"]), end)
      if row["rear_contact_s"]:
        self.assertLessEqual(float(row["rear_contact_s"]), float(row["rear_end_s"]))
      other = self.by[run, profile, arm, "gps" if pose == "integrated" else "integrated"]
      self.assertEqual(row["rear_end_s"], other["rear_end_s"])
      self.assertEqual(row["rear_contact_s"], other["rear_contact_s"])

  def test_launch_contact_and_censoring(self):
    for row in self.by.values():
      self.assertEqual(bool(row["launch_s"]), int(row["restarts"]) > 0)
      self.assertEqual(bool(row["launch_s"]), bool(row["launch_people"]))
      if row["launch_s"]:
        self.assertLess(float(row["stop_s"]), float(row["launch_s"]))
        self.assertGreater(float(row["peak_kph"]), 0.)
        self.assertGreaterEqual(int(row["occupied_restarts"]), int(row["launch_people"] != "-"))
      else:
        self.assertEqual((float(row["travel_m"]), float(row["peak_kph"])), (0., 0.))
      if row["back_s"]:
        self.assertLess(float(row["loss_s"]), float(row["back_s"]))
      if row["restop_s"]:
        self.assertLess(float(row["launch_s"]), float(row["restop_s"]))
      if row["contact_s"]:
        self.assertEqual(row["contact_s"], row["end_s"])
        self.assertEqual(row["terminal_stop"], "")
        self.assertLess(float(row["launch_s"]), float(row["contact_s"]))
        self.assertEqual(float(row["gap_m"]), 0.)
      else:
        self.assertFalse(row["contact_ids"] or row["impact_kph"])
        self.assertGreater(float(row["gap_m"]), 0.)

  def test_response_time_is_not_the_same_as_forward_motion(self):
    for run in ("96", "104"):
      r = self.by[run, "live40", "drop20", "integrated"]
      self.assertLess(float(r["back_s"]), float(r["launch_s"]))
      self.assertTrue(0. < float(r["travel_m"]) < .001)
    for pose in ("integrated", "gps"):
      for run, person in (("107", "83"), ("96", "56")):
        r = self.by[run, "live40", "drop40", pose]
        self.assertEqual(r["contact_ids"], person)
        self.assertGreater(float(r["contact_s"]), float(r["back_s"]))
        self.assertNotIn(person, r["launch_people"].split("+"))
    r = self.by["104", "live40", "drop30", "integrated"]
    self.assertEqual((r["contact_ids"], r["impact_kph"]), ("83", "0.0"))
    self.assertLess(float(r["restop_s"]), float(r["contact_s"]))
    self.assertFalse(self.by["104", "live40", "drop30", "gps"]["contact_s"])
