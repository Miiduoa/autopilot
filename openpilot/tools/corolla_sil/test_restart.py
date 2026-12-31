"""Check causality, contact windows and the limits of clearance evidence."""
import unittest

import numpy as np

from openpilot.common.hardware import PC
from openpilot.tools.corolla_sil.crossing import EDGE, START
from openpilot.tools.corolla_sil.restart import (
  CLEAR_MARGIN, EVENT, EVENTS, POLICIES, ClearanceTrack, Encounter, FaultStream, first_contact, run, score, walker,
)

CASES = {e.name: e for e in EVENTS}


def observe(track, frame, y):
  return track.lead(frame * .05, (10., y) if y is not None else None, "retained")


class TestClearance(unittest.TestCase):
  def test_memory_requires_standstill(self):
    for standstill in (False, True):
      track = ClearanceTrack()
      track.standstill = standstill
      self.assertIsNotNone(observe(track, 0, 0.))
      self.assertEqual(observe(track, 62, None) is not None, standstill)

  def test_nine_fresh_samples_span_four_hundred_ms(self):
    for direction in (-1, 1):
      track = ClearanceTrack()
      track.standstill = True
      observe(track, 0, 0.)
      for i in range(1, 9):
        self.assertIsNotNone(observe(track, i, direction * 2.))
      self.assertIsNone(observe(track, 9, direction * 2.))

  def test_clearance_needs_same_side_without_gaps(self):
    for interrupt in (None, -2., EDGE + CLEAR_MARGIN, 0.):
      track = ClearanceTrack()
      track.standstill = True
      observe(track, 0, 0.)
      for i in range(1, 9):
        observe(track, i, 2.)
      self.assertIsNotNone(observe(track, 9, interrupt))
      for i in range(10, 18):
        self.assertIsNotNone(observe(track, i, 2.))
      self.assertIsNone(observe(track, 18, 2.))

  def test_jump_and_missing_track_cannot_complete_continuous_departure(self):
    for interrupt in (None, 2.):
      track = ClearanceTrack(continuous=True)
      track.standstill = True
      observe(track, 0, 0.)
      observe(track, 1, interrupt)
      for i in range(2, 20):
        self.assertIsNotNone(observe(track, i, 2.))
      # A new in-path observation restores the link. Then traverse the edge.
      for i in range(20, 41):
        self.assertIsNotNone(observe(track, i, min(2., .12 * (i - 20))))
      self.assertIsNone(observe(track, 41, 2.))

  def test_expiry_applies_at_delivery_not_capture(self):
    for length, expected in ((3000, True), (3050, False)):
      stream = FaultStream(Encounter("boundary", length), "retained")
      for ms in range(0, 13151, 50):
        lead = stream.update(ms, (15., 0.))
      self.assertEqual(lead is not None, expected)
      self.assertIsNotNone(stream.update(13200, (15., 0.)))

  def test_short_wrong_positions_and_sustained_false_clearance(self):
    for duration in (200, 400, 450):
      for policy in ("confirm", "continuous"):
        stream = FaultStream(Encounter("shift", wrong_ms=duration), policy)
        assert isinstance(stream.track, ClearanceTrack)
        stream.track.standstill = True
        for ms in range(0, 10551, 50):
          lead = stream.update(ms, (15., 0.))
        self.assertEqual(lead is None, policy == "confirm" and duration == 450)

  def test_fault_windows_are_half_open(self):
    for name, last, recovery in (("wrong_200", (1., 2.), 200), ("loss_5000", None, 5000)):
      event = CASES[name]
      self.assertEqual(event.corrupt(-1, (1., 0.)), (1., 0.))
      self.assertEqual(event.corrupt(recovery - 1, (1., 0.)), last)
      self.assertEqual(event.corrupt(recovery, (1., 0.)), (1., 0.))
      self.assertIsNone(event.corrupt(0, None))

  def test_identical_sensor_histories_under_different_truth(self):
    for hidden, actual in (("hidden_stay", "hidden_depart"), ("false_departure", "visible_depart")):
      for policy in POLICIES:
        a, b = (FaultStream(CASES[name], policy) for name in (hidden, actual))
        for ms in range(0, 19000, 50):
          t = ms / 1000.
          for s in (a, b):
            if isinstance(s.track, ClearanceTrack):
              s.track.standstill = t >= 7.
          self.assertEqual(a.update(ms, (32., walker(a.event).y(t))), b.update(ms, (32., walker(b.event).y(t))))
        self.assertEqual(a.received, b.received)
        self.assertNotEqual(walker(a.event).y(19.), walker(b.event).y(19.))


class TestRestartGeometry(unittest.TestCase):
  def check_hit(self, actual: float | None, expected: float):
    if actual is None:
      self.fail("Expected contact")
    self.assertAlmostEqual(actual, expected)

  def test_front_reaches_before_or_after_departure(self):
    # The front reaches the near edge x=1 at 1 m/s. y leaves the swept
    # width just before t=11, so a first arrival there at t=11 misses.
    t = np.arange(2201) / 100.
    front = np.maximum(0., t - EVENT)
    self.check_hit(first_contact(CASES["hidden_stay"], t, front, 1.3), 11.)
    self.assertIsNone(first_contact(CASES["visible_depart"], t, front, 1.3))
    self.check_hit(first_contact(CASES["visible_depart"], t, front, 1.28), 10.98)
    self.check_hit(first_contact(CASES["visible_depart"], t, t, 10.3), EVENT)
    self.check_hit(first_contact(CASES["visible_depart"], t, t, 5.3), 5.)

  def test_missing_split_sample_is_invalid(self):
    with self.assertRaises(ValueError):
      first_contact(CASES["hidden_stay"], np.array([0., 10.1]), np.zeros(2), 1.3)


@unittest.skipUnless(PC, "Desktop simulation only")
class TestRestartLoop(unittest.TestCase):
  def compare(self, occupied, cleared, policy):
    a, b = CASES[occupied], CASES[cleared]
    loop_a, r_a = run(a, "nominal", policy)
    loop_b, r_b = run(b, "nominal", policy)
    assert isinstance(loop_a.stream, FaultStream) and isinstance(loop_b.stream, FaultStream)
    self.assertEqual(loop_a.stream.received, loop_b.stream.received)
    self.assertEqual(r_a.t.shape, r_b.t.shape)
    for key in ("lead_present", "should_stop", "a_target", "acc_sent", "pcm_cmd", "x", "v_true"):
      np.testing.assert_array_equal(r_a.cols[key], r_b.cols[key])
    hold = score(a, "nominal", policy, loop_a, r_a)
    clear = score(b, "nominal", policy, loop_b, r_b)
    self.assertIsNone(clear["contact_s"])
    self.assertIsNone(hold["first_correct_s"])
    self.assertEqual(hold["moved_s"], clear["moved_s"])
    if hold["contact_s"] is not None:
      self.assertIsNone(hold["end_kph"])
      self.assertIsNone(hold["terminal_stop"])
      self.assertAlmostEqual(hold["occupied_travel_m"], hold["initial_gap_m"])
      self.assertLess(hold["positive_s"], hold["moved_s"])
      self.assertLess(hold["moved_s"], hold["moved_10cm_s"])
      self.assertLess(hold["moved_10cm_s"], hold["contact_s"])
      # Scoring ignores values after first contact.
      r_a.cols["v_true"][r_a.t > START + EVENT + hold["contact_s"] + .02] = 0.
      self.assertEqual(hold, score(a, "nominal", policy, loop_a, r_a))

  def test_unobserved_departure(self):
    self.compare("hidden_stay", "hidden_depart", "retained")

  def test_misassociated_departure(self):
    self.compare("false_departure", "visible_depart", "continuous")

  def test_stopped_conflict_without_clearance(self):
    event = CASES["hidden_stay"]
    row = score(event, "nominal", "continuous", *run(event, "nominal", "continuous"))
    self.assertIsNone(row["first_received_s"])
    self.assertIsNone(row["positive_s"])
    self.assertEqual(row["travel_m"], 0.)
    self.assertTrue(row["terminal_stop"])
    self.assertFalse(row["moved_occupied"])
