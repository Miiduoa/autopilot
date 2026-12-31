"""Packet history, shifted exposure and desktop Toyota input timing."""
from collections import Counter
import csv
from itertools import product
import unittest

import numpy as np

from openpilot.tools.corolla_sil import lane_intent, traffic
from openpilot.tools.corolla_sil import traffic_delay as td
from openpilot.tools.corolla_sil import traffic_release as tr
from openpilot.tools.corolla_sil import traffic_release_neighbors as tn
from openpilot.tools.corolla_sil.test_traffic import change, track


def source(timing, observations, prediction=()):
  times = [td.clock(k // 2, timing).latest for k in range(41)]
  return {"current": tuple(t in observations for t in times), "projected": (False,) * 41,
          "aligned": tuple(t in prediction for t in times)}


def score(data, nudge):
  order = np.argsort(data[:, 1], kind="stable")
  offsets = np.searchsorted(data[order, 1], np.arange(161))
  return tr.exposure(data, order, offsets, traffic.Event("change", 30, 3, 2), nudge)


class TestTrafficRelease(unittest.TestCase):
  def test_release_requires_distinct_packets(self):
    # Packet -2 warns. The clear capture -1 is repeated through the dropout.
    # At 0.6 s, capture 3 supplies the second distinct clear observation.
    observations = source("burst", {-2})
    result = tr.veto(observations, "burst")
    self.assertEqual(result["floor"], observations["current"])
    self.assertEqual(result["floor"][2:12], (True,) * 2 + (False,) * 8)
    self.assertEqual(result["held"], (False,) * 2 + (True,) * 10 + (False,) * 29)
    self.assertEqual(tr.veto(source("delay", {-2}), "delay")["held"][2:8], (True,) * 4 + (False,) * 2)
    self.assertEqual(tr.veto(source("burst", {-1}), "burst")["held"][4:16], (True,) * 10 + (False,) * 2)

  def test_reset_and_forecast_only(self):
    result = tr.veto(source("fresh", {3, 5}, {9}), "fresh")
    # A renewed warning resets the clear count. The forecast at 9 is
    # forwarded as is, but does not independently latch an observed veto.
    self.assertEqual(result["held"][::2], tuple(i in {3, 4, 5, 6, 9} for i in range(21)))
    self.assertEqual(result["floor"][::2], tuple(i in {3, 5, 9} for i in range(21)))
    self.assertFalse(any(result["projected"]))
    self.assertEqual(result["aligned"][::2], tuple(i == 9 for i in range(21)))

  def test_bad_history_and_causality(self):
    original = source("burst", {-1}, {-2})
    changed = source("burst", {-1, 3, 4}, {-2, 5})
    for mode in tr.MODES:
      self.assertEqual(tr.veto(original, "burst")[mode][:12], tr.veto(changed, "burst")[mode][:12])
    with self.assertRaises(ValueError):
      tr.veto({**original, "current": original["current"][:-1]}, "burst")
    with self.assertRaises(ValueError):
      tr.veto({**original, "current": original["current"][:10] + (False,) * 31}, "burst")

  def test_stale_opening_gap(self):
    # Front vehicle appears to be moving away at 2.6 m/s. A gap of
    # 0.72 m at -0.1 s projects to 2.28 m when the driver nudges.
    d = 4. + .72 + .26 * (np.arange(60) - 9)
    data = np.vstack((change(), track(4, 2, ahead=d)))
    order = np.argsort(data[:, 1], kind="stable")
    offsets = np.searchsorted(data[order, 1], np.arange(161))
    signals = td.signals(data, order, offsets, traffic.Event("change", 30, 3, 2), "burst")
    decisions = tr.veto(signals, "burst")
    self.assertEqual([decisions[k][10] for k in tr.MODES], [True, False, True, True])

  def test_moving_score_window_and_missing_data(self):
    d = np.full(60, 15.)
    d[15], d[39] = 5., 6.
    data = np.vstack((change(), track(4, 2, ahead=d)))
    np.testing.assert_allclose(score(data, 10), (1., .5), atol=1e-9)
    np.testing.assert_allclose(score(data, 18), (2., 2.9), atol=1e-9)
    data[39, 5] = 531. / traffic.FT
    self.assertIsNone(score(data, 18))
    self.assertIsNotNone(score(data, 10))
    self.assertIsNone(score(change(), 18))
    with self.assertRaises(ValueError):
      score(change()[:39], 18)
    with self.assertRaises(ValueError):
      score(change(), 11)

  def test_shift_virtual_driver_only(self):
    self.assertEqual(lane_intent.NUDGE_FRAME, 10)
    signal = tuple(10 <= i < 12 or i >= 20 for i in range(41))
    self.assertIsNone(tr.replay(17., "right", 10, signal).request_s)
    later = tr.replay(17., "right", 18, signal)
    self.assertEqual((later.request_s, later.late_bsm_s, later.persisted, later.overlap_frames), (.9, 1., True, 21))
    self.assertEqual(lane_intent.NUDGE_FRAME, 10)
    with self.assertRaises(ValueError):
      tr.replay(17., "right", 18, ())
    self.assertEqual(lane_intent.NUDGE_FRAME, 10)

  def test_neighbor_audit_counts_hidden_alerts(self):
    # Two neighbors in front are closer than the one behind, but the 4 m
    # rear corridor means only the third-ranked track warns here.
    data = np.vstack([track(i, lane, ahead=d, count=1) for i, lane, d in
                      ((1, 2, 0.), (2, 3, 0.), (3, 2, 6.2), (4, 2, 6.3), (5, 2, -8.5))])
    reports = tn.neighbors(data, 0, np.arange(5), 2)
    self.assertEqual([(r["other"], r["measured"], r["warnings"]) for r in reports], [(3, False, 1), (4, False, 1)])


def read(stem):
  with (td.REPORTS / (stem + ".csv")).open(newline="") as f:
    return list(csv.DictReader(f))


class TestTrafficReleaseEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.totals = {(float(r["nudge_s"]), r["kind"], r["timing"], r["policy"]): {k: int(v) for k, v in r.items()
                  if k not in ("nudge_s", "kind", "timing", "policy")} for r in read("traffic_release")}
    cls.samples = {(int(r["case"]), float(r["nudge_s"]), r["timing"], r["policy"]): r for r in read("traffic_release_cases")}

  def test_completeness_and_original_controls(self):
    self.assertEqual(set(self.totals), set(product((.5, .9), ("change", "steady"), td.TIMING, tr.MODES)))
    self.assertEqual(len(self.totals), len(read("traffic_release")))
    self.assertEqual(len(self.samples), len(read("traffic_release_cases")))
    for r in read("traffic_delay"):
      if r["policy"] in ("projected", "aligned"):
        totals = self.totals[.5, r["kind"], r["timing"], r["policy"]]
        for k, v in totals.items():
          if k in r:
            self.assertEqual(v, int(r[k]))
    for r in read("traffic_delay_cases"):
      key = int(r["case"]), .5, r["timing"], r["policy"]
      if key in self.samples:
        for k, v in r.items():
          self.assertEqual(self.samples[key][k], v)

  def test_counts_and_monotone_veto(self):
    for (nudge, kind, timing, mode), stats in self.totals.items():
      expected = {(.5, "change"): (308, 285, 21), (.5, "steady"): (174, 144, 94),
                  (.9, "change"): (294, 272, 15), (.9, "steady"): (174, 144, 96)}
      self.assertEqual((stats["cases"], stats["eligible"], stats["eligible_close"]), expected[nudge, kind])
      self.assertLessEqual(stats["overlap"], stats["close"])
      self.assertLessEqual(stats["close"], stats["near4"])
      self.assertLessEqual(stats["near4"], stats["requests"])
      self.assertEqual(stats["eligible"], stats["requests"] + stats["extra_blocks"] + stats["eligible_close"] - stats["close"])
      self.assertEqual(stats["late"], stats["persisted"])
      for ref in ("projected", "aligned", "floor"):
        base = self.totals[nudge, kind, timing, ref]
        self.assertEqual(stats["close"], base["close"] + stats[ref + "_new_close"] - stats[ref + "_avoided_close"])
        self.assertEqual(stats["extra_blocks"], base["extra_blocks"] + stats[ref + "_new_extra"] - stats[ref + "_released_extra"])
        if (ref == "aligned" and mode in ("floor", "held")) or (ref == "floor" and mode == "held"):
          self.assertEqual((stats[ref + "_new_close"], stats[ref + "_released_extra"]), (0, 0))

  def test_residual_cases(self):
    self.assertTrue(tr.EXAMPLES <= {key[0] for key in self.samples})
    self.assertEqual(len(self.samples), 13 * 2 * 3 * 4)
    near, late = Counter(), Counter()
    for (number, nudge, timing, mode), r in self.samples.items():
      ref = self.samples[number, nudge, "fresh", "projected"]
      for k in ("kind", "eligible", "gap_min", "closest_s"):
        self.assertEqual(r[k], ref[k])
      self.assertTrue(nudge <= float(r["closest_s"]) <= nudge + 2.)
      if r["request_s"]:
        self.assertEqual(float(r["request_s"]), nudge)
        self.assertEqual((r["eligible"], r["warning_at_nudge"]), ("True", "False"))
        if float(r["gap_min"]) <= 2.:
          near[nudge, r["kind"], timing, mode] += 1
          late[nudge, r["kind"], timing, mode] += int(bool(r["late_warning_s"]))
      if r["late_warning_s"]:
        self.assertTrue(float(r["request_s"]) < float(r["late_warning_s"]) <= 2.)
        self.assertEqual(r["persisted"], "True")
    for key, stats in self.totals.items():
      self.assertEqual((near[key], late[key]), (stats["close"], stats["late_close"]))

  def test_release_tradeoffs(self):
    for number in (79, 82):
      self.assertEqual(self.samples[number, .5, "burst", "aligned"]["request_s"], "0.5")
      for mode in ("floor", "held"):
        self.assertEqual(self.samples[number, .5, "burst", mode]["request_s"], "")
        self.assertLess(float(self.samples[number, .5, "burst", mode]["gap_min"]), 2.)
      self.assertGreater(float(self.samples[number, .9, "burst", "held"]["gap_min"]), 2.)
      self.assertEqual(self.samples[number, .9, "burst", "held"]["request_s"], "")
    self.assertEqual(self.samples[79, .9, "burst", "floor"]["request_s"], "0.9")
    self.assertEqual(self.samples[82, .9, "burst", "floor"]["request_s"], "")
    self.assertEqual(self.samples[36, .9, "fresh", "floor"]["request_s"], "0.9")
    self.assertEqual(self.samples[36, .9, "fresh", "held"]["request_s"], "")
    for number, late in ((41, "0.8"), (308, ""), (467, "1.0")):
      self.assertEqual(self.samples[number, .5, "delay", "held"]["request_s"], "0.5")
      self.assertEqual(self.samples[number, .5, "delay", "held"]["late_warning_s"], late)
    for mode, close, extra, late in (("projected", 24, 125, 99), ("aligned", 19, 126, 183),
                                     ("floor", 16, 161, 176), ("held", 15, 177, 174)):
      rows = [stats for key, stats in self.totals.items() if key[-1] == mode]
      self.assertEqual([sum(r[k] for r in rows) for k in ("close", "extra_blocks", "late")], [close, extra, late])
    held = [stats for key, stats in self.totals.items() if key[-1] == "held"]
    self.assertEqual(sum(r["floor_avoided_close"] for r in held), 1)
    self.assertEqual(sum(r["floor_new_extra"] for r in held), 16)

  def test_which_neighbor_was_blocked(self):
    rows = read("traffic_release_neighbors")
    records = {(int(r["case"]), float(r["tick_s"]), int(r["rank"])): r for r in rows}
    self.assertEqual(set(records), {(n, tick / 10., rank) for n, ticks in tn.TICKS.items() for tick in ticks for rank in (1, 2)})
    for r in rows:
      front, length = float(r["front_m"]), float(r["length_m"])
      self.assertAlmostEqual(traffic.gap(front, length), float(r["gap_m"]), delta=2e-5)
      self.assertEqual(str(traffic.warning(front, length)), r["measured"])
    # The sole extra close case covered by holding a second packet is
    # attributable to two different tracks at warning and at minimum gap.
    early, clear, minimum = (records[36, tick, 1] for tick in (.8, .9, 2.9))
    self.assertEqual((early["other"], early["warnings"], early["measured"]), ("305", "1", "True"))
    self.assertEqual((clear["other"], clear["warnings"]), ("305", "0"))
    self.assertEqual(minimum["other"], "301")
    self.assertEqual(minimum["gap_m"], self.samples[36, .9, "fresh", "held"]["gap_min"])
    for case in (79, 82):
      for nudge in (.5, .9):
        observed = records[case, nudge, 1]
        self.assertEqual(observed["gap_m"], self.samples[case, nudge, "burst", "held"]["gap_min"])
        self.assertEqual(observed["other"], records[case, -.1, 1]["other"])
