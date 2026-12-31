"""Synthetic saved outcomes and capture-time box matches. No simulation or external data."""
import unittest

import numpy as np

from openpilot.tools.corolla_sil.kitti_labels import Sequence
from openpilot.tools.corolla_sil.moving_attribution import attribute
from openpilot.tools.corolla_sil.moving_projection import Prediction


def example(detections, *, method="cross", contact="0", stop=.5, scored=6, alert=.2, lag=2):
  # The camera window is [2,11]. ID 0 predates the window, ID 1 appears at frame 3.
  people = np.array([[t, pid] for t in range(12) for pid in (0, 1) if pid == 0 or t >= 3], dtype=float)
  seq = Sequence(np.zeros((3, 4)), 12, people)
  captures = np.array([[t, 1, 0, 0, 5] for t, _, _ in detections], dtype=float).reshape(-1, 5)
  owner = np.array([pid for _, pid, _ in detections], dtype=int)
  selected = np.array([yes for _, _, yes in detections], dtype=bool)
  pred = Prediction(method, np.arange(len(owner)), captures[:, 0].astype(int) + lag, np.zeros((len(owner), 2)), selected)
  row = {
    "seq": "15", "start": "2", "end": "11", "source": "regionlets", "method": method, "hold": "3" if method == "cross" else "0",
    "plant": "slow", "frames_scored": str(scored), "end_s": str(stop), "contact": str(bool(contact)), "contact_s": str(stop) if contact else "",
    "contact_ids": contact, "contact_id": contact.split("+")[0], "alert_s": str(alert) if alert is not None else "",
  }
  return attribute(row, seq, captures, owner, pred)


class TestMovingAttribution(unittest.TestCase):
  def test_capture_cutoff_and_contact_inclusive(self):
    # Frame 1 arrives inside the window but was photographed before it began.
    # Frame 5 arrives at contact, and frame 6 arrives too late.
    row, = example([(1, 0, True), (2, 0, False), (5, 0, True), (6, 1, True)], alert=.5)
    self.assertTrue(row["pre_window_label"])
    self.assertEqual((row["first_label_frame"], row["label_s"], row["match_s"], row["selected_s"]), (0, 0., .2, .5))
    self.assertEqual((row["label_lead_s"], row["match_lead_s"], row["selected_lead_s"]), (.5, .3, 0.))
    self.assertTrue(row["in_first_alert"])
    self.assertFalse(row["other_matched"])

  def test_rounded_contact_does_not_include_a_late_receipt(self):
    row, = example([(2, 0, False), (5, 0, True)], stop=.5, scored=5, alert=None)
    self.assertEqual(row["match_s"], .2)
    self.assertIsNone(row["selected_s"])
    self.assertFalse(row["other_only"])

  def test_tied_contacts_other_and_unmatched_alerts(self):
    a, b = example([(2, -1, True), (3, 1, True), (4, 0, False)], contact="0+1")
    self.assertEqual((a["person_id"], b["person_id"]), (0, 1))
    self.assertTrue(a["other_only"] and a["unmatched_selected"] and a["other_matched"])
    self.assertIsNone(a["selected_lead_s"])
    self.assertEqual((b["label_s"], b["match_s"], b["selected_s"]), (.1, .3, .3))
    self.assertFalse(b["in_first_alert"] or b["other_only"] or b["other_matched"])
    self.assertTrue(b["active_person_at_end"])

  def test_hold_replaced_and_expired(self):
    retained, = example([(2, 0, True)])
    replaced, = example([(2, 0, True), (3, 1, True)])
    expired, = example([(2, 0, True)], stop=.6, scored=7)
    immediate, = example([(2, 0, True)], method="either")
    self.assertTrue(retained["active_person_at_end"])
    self.assertTrue(replaced["active_at_end"] and replaced["in_first_alert"])
    self.assertFalse(replaced["active_person_at_end"])
    self.assertFalse(expired["active_at_end"] or immediate["active_at_end"])

  def test_no_contact_keeps_window_without_an_invented_target(self):
    row, = example([(2, 1, True)], contact="", stop=.9, scored=10)
    self.assertEqual(row["contact"], "False")
    for field in ("person_id", "label_s", "match_s", "selected_s", "other_only", "selected_lead_s", "active_person_at_end"):
      self.assertIsNone(row[field])

  def test_invalid_replay(self):
    for change in ({"contact": "0+0"}, {"contact": "3"}, {"contact": ""}, {"lag": 1}, {"alert": .4}, {"scored": 7}):
      with self.subTest(change=change), self.assertRaises(ValueError):
        example([(2, 0, True)], **change)
