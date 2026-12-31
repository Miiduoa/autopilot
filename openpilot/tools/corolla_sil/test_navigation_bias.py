"""Causal switch detection and the ambiguity of the relative position reference."""
from collections import Counter
from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np

from openpilot.tools.corolla_sil import navigation_arrival as arrival
from openpilot.tools.corolla_sil import navigation_bias as bias
from openpilot.tools.corolla_sil import navigation_gap as gap
from openpilot.tools.corolla_sil import navigation_revisit as revisit
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


class TestAlignment(unittest.TestCase):
  def setUp(self):
    network = self.enterContext(patch("requests.sessions.Session.request", side_effect=AssertionError("Network access")))
    self.addCleanup(network.assert_not_called)

  def test_course_wrap_and_direction(self):
    np.testing.assert_allclose(bias.left(90.), [0., 1.], atol=1e-10)
    np.testing.assert_allclose(bias.left(0.), [-1., 0.], atol=1e-10)
    a = arrival.Observation(0, 0, gap.EXTERNAL, (121., 25.), 358.)
    move = np.array([0., 12.]) + 4. * bias.left(a.bearing)
    target = a.location + move / arrival.nav._scale(a.location[1])
    b = arrival.Observation(1, 1, gap.INTERNAL, tuple(target), 2.)
    estimate = bias.lateral(a, b)
    assert estimate is not None
    self.assertAlmostEqual(estimate, 4.)
    self.assertIsNone(bias.lateral(a, replace(b, bearing=20.)))
    self.assertIsNone(bias.lateral(a, replace(b, bearing=float("nan"))))
    self.assertIsNone(bias.lateral(a, replace(b, location=a.location)))
    self.assertIsNone(bias.lateral(a, replace(b, time=0)))

  def test_confirmation_and_sign_without_backfilling(self):
    _, truth, _ = bias.twins()
    for mode, offset in (("left8", 8.), ("right4", -4.)):
      feed = bias.feed(truth, mode)
      receiver = bias.RelativeFix()
      for obs in feed[:4]:
        receiver.consume(obs)
      self.assertFalse(any(receiver.valid.values()))
      self.assertIsNone(receiver.confirmed)
      assert receiver.detected is not None
      self.assertAlmostEqual(receiver.detected, offset)
      for obs in feed[4:]:
        receiver.consume(obs)
        self.assertTrue(receiver.valid[obs.source])
        assert receiver.confirmed is not None and receiver.fix is not None
        self.assertAlmostEqual(receiver.confirmed, offset)
        self.assertAlmostEqual(receiver.fix.latitude, 0., places=10)
        self.assertAlmostEqual(receiver.fix.longitude, obs.location[0], places=10)
        self.assertEqual(receiver.history[-1], obs)
      self.assertAlmostEqual(feed[3].location[1] * arrival.nav.SCALE, offset)

  def test_transient_stale_and_long_gap_have_no_correction(self):
    stream, base, _ = bias.twins()
    alternatives = [
      bias.feed(base, "spike"),
      stream[:4] + [replace(stream[4], stamp=stream[3].stamp)],
      stream[:4] + stream[5:],
      stream[:4] + [replace(stream[4], location=stream[4].location[::-1])],
    ]
    for reports in alternatives:
      counts = bias.monitor(reports)
      self.assertEqual((counts["suspected"], counts["confirmed"]), (1, 0))
    for mode in ("clean", "both8"):
      self.assertEqual(bias.monitor(bias.feed(base, mode))["suspected"], 0)

  def test_previous_source_not_assumed_correct_in_scoring(self):
    stream, center, parallel = bias.twins()
    old, new = bias.paired(stream, np.zeros(2), center)
    a, b = bias.paired(stream, np.zeros(2), parallel)
    self.assertEqual((old["visit_s"], old["removed_s"]), (a["visit_s"], a["removed_s"]))
    self.assertEqual((new["visit_s"], new["removed_s"]), (b["visit_s"], b["removed_s"]))
    self.assertEqual((new["visit_s"], new["removed_s"]), (4, 6))
    self.assertTrue(old["missed_removal"])
    self.assertTrue(b["early_removal"])
    self.assertFalse(new["missed_removal"] or a["early_removal"])

  def test_common_bias_and_no_leakage(self):
    _, track, _ = bias.twins()
    varied = track.copy()
    varied[31:] = 0.
    for mode in bias.OFFSETS:
      self.assertEqual(bias.feed(track, mode)[:4], bias.feed(varied, mode)[:4])
    goal = arrival.offset_point(track[35], 8.)
    before, after = bias.paired(bias.feed(track, "both8"), goal, track)
    self.assertEqual(before, after)
    self.assertTrue(after["early_removal"])

  def test_requires_two_prior_and_resets_on_return(self):
    reports, _, _ = bias.twins()
    self.assertFalse(bias.monitor(reports[2:])["suspected"])
    self.assertFalse(bias.monitor([reports[0], reports[2], *reports[3:]])["suspected"])
    receiver = bias.RelativeFix()
    for obs in reports[:5]:
      receiver.consume(obs)
    self.assertIsNotNone(receiver.offset)
    receiver.consume(replace(reports[5], source=gap.EXTERNAL))
    self.assertIsNone(receiver.offset)


class TestBiasEvidence(unittest.TestCase):
  def test_streams_not_multiplied_by_destination(self):
    signals = read("navigation_bias_signals")
    self.assertEqual([r["mode"] for r in signals], list(bias.OFFSETS))
    for r in signals:
      self.assertEqual(int(r["streams"]), 104)
      self.assertLessEqual(int(r["confirmed"]), int(r["suspected"]))
      self.assertEqual(int(r["left"]) + int(r["right"]), int(r["confirmed"]))
      if r["mode"] in ("clean", "both8", "spike"):
        self.assertEqual(int(r["confirmed"]), 0)
      elif r["mode"].startswith("left"):
        self.assertEqual(int(r["right"]), 0)
      else:
        self.assertEqual(int(r["left"]), 0)
    shifted = [r for r in signals if r["mode"].startswith(("left", "right"))]
    self.assertEqual(sum(int(r["confirmed"]) for r in shifted), 273)

  def test_paired_shift_tradeoffs_and_gross_changes(self):
    recorded = [r for r in read("navigation_bias") if r["suite"] == "recorded"]
    pairs = {(r["mode"], r["arm"]): Counter({k: int(v) for k, v in r.items() if k not in ("suite", "mode", "arm")}) for r in recorded}
    self.assertEqual((len(pairs), len(recorded)), (16, 16))
    for mode in bias.OFFSETS:
      a, b = pairs[mode, "revisit"], pairs[mode, "relative"]
      for row in (a, b):
        self.assertEqual((row["cases"], row["expected_visit"], row["expected_removal"]), (312, 104, 45))
        self.assertEqual(row["late_removal"], 0)
        self.assertLessEqual(row["missed_visit"] + row["late_visit"], 104)
        self.assertLessEqual(row["invalid"], row["updates"])
      for key in ("early_removal", "missed_removal"):
        self.assertEqual(b[key], a[key] - b["fixed_" + key] + b["new_" + key])
      if mode in ("clean", "both8", "spike"):
        self.assertEqual(a, b)
    for arm, early, missed, late in (("revisit", 117, 99, 45), ("relative", 19, 18, 147)):
      shifted = sum((pairs[m, arm] for m in ("left4", "right4", "left8", "right8")), Counter())
      self.assertEqual((shifted["early_removal"], shifted["missed_removal"], shifted["late_visit"]), (early, missed, late))
      if arm == "relative":
        self.assertEqual((shifted["fixed_early_removal"], shifted["new_early_removal"]), (103, 5))
        self.assertEqual((shifted["fixed_missed_removal"], shifted["new_missed_removal"]), (82, 1))
    self.assertEqual((pairs["old8", "revisit"]["early_removal"], pairs["old8", "relative"]["early_removal"]), (2, 42))
    self.assertEqual((pairs["old8", "revisit"]["missed_removal"], pairs["old8", "relative"]["missed_removal"]), (33, 41))

  def test_published_counterexamples_replay(self):
    reports, center, parallel = bias.twins()
    fixtures = [("new_wrong", reports, center), ("old_wrong", reports, parallel), *revisit.stresses()]
    rows = []
    for name, data, track in fixtures:
      rows.extend(bias.summary("synthetic", name, [bias.paired(data, np.zeros(2), track)]))
    expected = [r for r in read("navigation_bias") if r["suite"] == "synthetic"]
    self.assertEqual(expected, [{k: str(v) for k, v in row.items()} for row in rows])
    self.assertIs(arrival._Receiver, bias.RelativeFix.__bases__[0])
