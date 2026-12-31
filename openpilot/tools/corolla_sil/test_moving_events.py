"""Synthetic 10 Hz occupancy timelines, including both recording boundaries."""
import unittest

import numpy as np

from openpilot.tools.corolla_sil.moving_events import extend, summarize


def bits(text: str) -> np.ndarray:
  return np.array([c == "1" for c in text], dtype=bool)


class TestMovingEvents(unittest.TestCase):
  def test_hold_extends_from_last_alert_and_never_looks_ahead(self):
    alerts = bits("00100100001")
    np.testing.assert_array_equal(extend(alerts, 0), alerts)
    np.testing.assert_array_equal(extend(alerts, 3), bits("00111111101"))
    np.testing.assert_array_equal(extend(alerts, 12), bits("00111111111"))
    for i in range(len(alerts)):
      np.testing.assert_array_equal(extend(alerts[:i], 3), extend(alerts, 3)[:i])
    np.testing.assert_array_equal(alerts, bits("00100100001"))

  def test_event_bounds_lag_and_longest_gaps(self):
    truth = bits("1110011011111111")
    alerts = bits("1000000000100100")
    s, events = summarize(truth, alerts, np.zeros(len(truth)), 0)
    self.assertEqual((s["events"], s["missed_events"], s["late_events"]), (3, 1, 1))
    self.assertEqual((s["occupied"], s["covered"], s["missed"], s["longest_miss"]), (13, 3, 10, 2))
    self.assertEqual(events, [
      {"start": 0, "end": 2, "frames": 3, "left_censored": 1, "right_censored": 0, "first": 0, "lag": 0, "covered": 1, "missed": 2, "longest_miss": 2},
      {"start": 5, "end": 6, "frames": 2, "left_censored": 0, "right_censored": 0, "first": None, "lag": None, "covered": 0, "missed": 2, "longest_miss": 2},
      {"start": 8, "end": 15, "frames": 8, "left_censored": 0, "right_censored": 1, "first": 10, "lag": 2, "covered": 2, "missed": 6, "longest_miss": 2},
    ])

  def test_falling_edges_and_exact_five_frame_horizon(self):
    for text, kind in (("01", "occupied"), ("001", "early"), ("0000001", "early"), ("00000001", "clear"),
                       ("0000000", "clear"), ("000000", "censored"), ("00", "censored")):
      with self.subTest(text=text):
        truth = bits(text)
        s, _ = summarize(truth, np.arange(len(truth)) == 0, np.zeros(len(truth)), 0)
        self.assertEqual(s["releases"], 1)
        for k in ("occupied", "early", "clear", "censored"):
          self.assertEqual(s[k + "_releases"], int(k == kind))
    # Occupancy after an alert resumes still qualifies, even with zero misses.
    s, _ = summarize(bits("000011"), bits("101111"), np.zeros(6), 0)
    self.assertEqual((s["releases"], s["early_releases"], s["missed"]), (1, 1, 0))

  def test_hold_changes_coverage_and_release_classification(self):
    for hold, active, covered, occupied, early in ((0, 1, 0, 0, 1), (3, 4, 2, 1, 0), (12, 7, 3, 0, 0)):
      s, events = summarize(bits("0011100"), bits("1000000"), np.zeros(7), hold)
      self.assertEqual((s["alerts"], s["active"], s["covered"], s["extra"]), (1, active, covered, active - covered))
      self.assertEqual((s["releases"], s["occupied_releases"], s["early_releases"]), (occupied + early, occupied, early))
      self.assertEqual(events[0]["lag"], None if hold == 0 else 0)
      self.assertEqual(events[0]["longest_miss"], 3 - covered)

  def test_speed_partition_and_no_events(self):
    speed = np.array([0., .099, .1, .499, .5, 5.])
    s, events = summarize(np.ones(6, bool), bits("010000"), speed, 0)
    self.assertTrue(all(type(value) is int for value in s.values()))
    self.assertEqual((s["nearstop_missed"], s["slow_missed"], s["moving_missed"]), (1, 2, 2))
    self.assertEqual((events[0]["left_censored"], events[0]["right_censored"], s["longest_miss"]), (1, 1, 4))
    for n in (0, 1, 12):
      s, events = summarize(np.zeros(n, bool), np.ones(n, bool), np.zeros(n), 3)
      self.assertEqual((s["events"], s["longest_miss"], s["extra"], s["releases"], events), (0, 0, n, 0, []))

  def test_randomized_conservation_and_past_window_reference(self):
    rng = np.random.default_rng(70)
    for n in range(1, 65):
      truth, alerts = rng.random(n) < .5, rng.random(n) < .17
      speed = rng.random(n)
      for hold in (0, 3, 12):
        expected = [alerts[max(0, i - hold):i + 1].any() for i in range(n)]
        np.testing.assert_array_equal(extend(alerts, hold), expected)
        s, events = summarize(truth, alerts, speed, hold)
        self.assertEqual(s["occupied"], s["covered"] + s["missed"])
        self.assertEqual(s["active"], s["covered"] + s["extra"])
        self.assertEqual(s["releases"], sum(s[k + "_releases"] for k in ("occupied", "early", "clear", "censored")))
        self.assertEqual([i for e in events for i in range(e["start"], e["end"] + 1)], np.flatnonzero(truth).tolist())
        for key in ("frames", "occupied", "missed", "extra"):
          self.assertEqual(s[key], sum(s[g + "_" + key] for g in ("nearstop", "slow", "moving")))
        for key in ("missed", "covered"):
          self.assertEqual(s[key], sum(e[key] for e in events))

  def test_invalid_frames_and_hold(self):
    flags = bits("10")
    for hold in (-1, True, .5, np.bool_(True)):
      self.assertRaises(ValueError, extend, flags, hold)
    for bad in (flags[:1], flags.astype(int), flags[:, None], np.ma.array(flags, mask=[0, 1])):
      with self.assertRaises(ValueError):
        summarize(flags, bad, np.zeros(2), 0)
      with self.assertRaises(ValueError):
        summarize(bad, flags, np.zeros(2), 0)
    for speed in (np.ones(3), np.zeros((2, 1)), flags, np.array([1., -1.]), np.array([np.inf, 0.]), np.array([0., np.nan])):
      with self.assertRaises(ValueError):
        summarize(flags, flags, speed, 0)
