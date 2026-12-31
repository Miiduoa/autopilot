"""Controlled delayed observations, packet loss, virtual intent and all-event accounting."""
import csv
from collections import Counter
from itertools import product
import unittest

import numpy as np

from openpilot.tools.corolla_sil import traffic
from openpilot.tools.corolla_sil import traffic_delay as td
from openpilot.tools.corolla_sil.test_traffic import change, track


def bundle(d, speed, *, lane=2, x=0., vx=0., backwards=False):
  ago = (np.arange(6) - 5.) / 10.
  ego = track(1, 3, count=6)
  neighbor = track(2, lane, count=6, ahead=d + speed * ago)
  neighbor[:, 4] = (1.5 * td.WIDTH + x + vx * ago) / traffic.FT
  if backwards:
    neighbor[-3, 4] = (1.5 * td.WIDTH + .9 * x) / traffic.FT
  return np.vstack((ego, neighbor))


def detect(data, age=.3):
  return td.warnings(data, 5, np.array([5, 11]), 2, td.Sample(0, -2, -5, age))


def compute(data, timing):
  order = np.argsort(data[:, 1], kind="stable")
  offsets = np.searchsorted(data[order, 1], np.arange(161))
  return td.signals(data, order, offsets, traffic.Event("change", 30, 3, 2), timing)


class TestTrafficDelay(unittest.TestCase):
  def test_clock_and_burst_history(self):
    self.assertEqual(td.clock(5, "fresh"), td.Sample(5, 3, 0, 0.))
    self.assertEqual(td.clock(5, "delay"), td.Sample(2, 0, -3, .3))
    self.assertEqual(td.clock(5, "burst"), td.Sample(-1, -3, -6, .6))
    self.assertEqual(td.clock(7, "burst"), td.Sample(4, 3, -1, .3))
    for tick, timing in product(range(21), td.TIMING):
      sample = td.clock(tick, timing)
      self.assertTrue(-8 <= sample.older < sample.recent < sample.latest <= tick)
      self.assertAlmostEqual(sample.latest + 10. * sample.age, tick)
      if timing == "burst":
        self.assertTrue({sample.older, sample.recent, sample.latest}.isdisjoint({0, 1, 2}))
    with self.assertRaises(ValueError):
      td.clock(-1, "fresh")
    with self.assertRaises(ValueError):
      td.clock(5, "bad")

  def test_forward_motion_and_departure_during_delay(self):
    # At +2 seconds the rear car reaches -9m, at +2.3 it reaches -7.8m.
    closing = bundle(-17., 4.)
    self.assertEqual(detect(closing), (False, False, False, True))
    self.assertFalse(any(detect(closing, 0.)))
    # A stale alert can also expire as the neighbor moves away.
    self.assertEqual(detect(bundle(5.9, 2.)), (True, True, True, False))
    for distance in (-8.63, 6.):
      self.assertTrue(all(detect(bundle(distance, 0.))))
    for distance in (-8.631, 6.001):
      self.assertFalse(any(detect(bundle(distance, 0.))))

  def test_center_and_consistent_inward_motion(self):
    for side in (-1, 1):
      lane = 2 + side
      inward = bundle(0., 0., lane=lane, x=3.5 * side, vx=-1. * side)
      self.assertEqual(detect(inward), (False, False, True, True))
      # One interval reverses despite the same net speed.
      reversed_last = bundle(0., 0., lane=lane, x=3.5 * side, vx=-1. * side, backwards=True)
      self.assertEqual(detect(reversed_last), (False, False, True, False))
      # Width-edge overlap is possible without center entry.
      self.assertEqual(detect(bundle(0., 0., lane=lane, x=3.5 * side, vx=-.5 * side)), (False, False, True, False))

  def test_short_history_and_disjoint_windows(self):
    data = bundle(-17., 4.)
    data[6, 0] = 0
    self.assertFalse(any(detect(data)))
    # Longitudinal overlap has ended by the time lateral entry occurs.
    leaving = bundle(5., 4., lane=3, x=3.5, vx=-1.)
    self.assertFalse(any(detect(leaving)))
    self.assertEqual(td.warnings(data, 5, np.array([5]), 2, td.clock(5, "fresh")), (False,) * 4)

  def test_no_prediction_from_lost_or_future_frames(self):
    data = np.vstack((change(), track(4, 2, ahead=12.)))
    baseline = compute(data, "burst")
    # Event row 30, blinker at row 10, missing packets are rows 10..12.
    fault = data.copy()
    fault[70:73, 5] = fault[10:13, 5]
    fault[:, 11:13] = 100.
    self.assertEqual(compute(fault, "burst"), baseline)
    self.assertNotEqual(compute(fault, "delay"), baseline)
    fault[73:, 5] = fault[13:60, 5]
    perturbed = compute(fault, "burst")
    for mode in td.MODES:
      self.assertEqual(perturbed[mode][:12], baseline[mode][:12])
      self.assertTrue(perturbed[mode][12])
      self.assertEqual(perturbed[mode][::2][:-1], perturbed[mode][1::2])

  def test_fixed_traffic_exposure_across_arms(self):
    data = np.vstack((change(), track(4, 2, ahead=np.linspace(16., -6., 60))))
    case, = traffic.trials(data)
    self.assertEqual(compute(data, "fresh")["projected"], case.signals["projected"])
    self.assertEqual(compute(data, "delay")["current"], case.signals["delayed"])
    old = compute(data, "fresh")
    data[91:, 5] = 9999.
    self.assertEqual(compute(data, "fresh"), old)

  def test_longer_history_after_dropouts(self):
    # At 0.90 s the packet from 0.60 s has arrived. The nominal 0.10 s
    # observation is lost, so the 1.4 m change spans 0.70 s, not 0.50 s.
    self.assertEqual(td.clock(9, "burst"), td.Sample(6, 4, -1, .3))
    d = 10.9 - .2 * (np.arange(60) - 16)
    data = np.vstack((change(), track(4, 2, ahead=d)))
    self.assertTrue(all(not signal[18] for signal in compute(data, "burst").values()))
    # Shifting the same car closer by 0.4 m leaves the observed sweep
    # outside the zone, but the aligned sweep reaches it in 2.3 s.
    data[60:, 5] -= .4 / traffic.FT
    self.assertEqual([mode for mode, signal in compute(data, "burst").items() if signal[18]], ["aligned"])


def read(stem):
  with (td.REPORTS / (stem + ".csv")).open(newline="") as f:
    return list(csv.DictReader(f))


class TestTrafficDelayEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.summary = {(r["kind"], r["timing"], r["policy"]): Counter({k: int(v) for k, v in r.items() if k not in ("kind", "timing", "policy")})
                   for r in read("traffic_delay")}
    cls.examples = read("traffic_delay_cases")

  def test_complete_pairs_and_denominators(self):
    self.assertEqual(set(self.summary), set(product(("steady", "change"), td.TIMING, td.MODES)))
    self.assertEqual(sum(r["late"] for r in self.summary.values()), 345)
    self.assertEqual(sum(r["late_close"] for r in self.summary.values()), 82)
    for (kind, timing, _), row in self.summary.items():
      self.assertEqual((row["cases"], row["eligible"]), (308, 285) if kind == "change" else (174, 144))
      self.assertEqual(row["eligible_close"], 21 if kind == "change" else 94)
      self.assertLessEqual(row["overlap"], row["close"])
      self.assertLessEqual(row["close"], row["near4"])
      self.assertLessEqual(row["near4"], row["requests"])
      self.assertLessEqual(row["late_close"], min(row["late"], row["close"]))
      self.assertLessEqual(row["late"], row["requests"])
      self.assertEqual(row["late"], row["persisted"])
      self.assertEqual(row["requests"] + row["extra_blocks"] + row["eligible_close"] - row["close"], row["eligible"])
      for ref in ("projected", "intrusion"):
        before = self.summary[kind, timing, ref]
        self.assertEqual(row["close"], before["close"] - row[ref + "_avoided_close"] + row[ref + "_new_close"])
        self.assertEqual(row["extra_blocks"], before["extra_blocks"] - row[ref + "_released_extra"] + row[ref + "_new_extra"])

  def test_matches_prior_exposures_and_all_residual_close_requests(self):
    reference = td.saved("traffic.csv") | td.saved("intrusion.csv")
    keyed = {(int(r["case"]), r["timing"], r["policy"]): r for r in self.examples}
    cases = {k[0] for k in keyed}
    self.assertEqual(len(cases), 29)
    self.assertEqual(len(keyed), len(self.examples))
    self.assertEqual(set(keyed), set(product(cases, td.TIMING, td.MODES)))
    self.assertTrue(set(td.EXAMPLES) <= cases)
    close, overlaps, late_close = Counter(), Counter(), Counter()
    for (number, timing, mode), row in keyed.items():
      original = reference[number, "absent"]
      self.assertAlmostEqual(float(row["gap_min"]), float(original["gap_min"]), delta=5.6e-6)
      self.assertEqual(row["closest_s"], original["closest_s"])
      self.assertEqual(row["eligible"], str(bool(original["request_s"])))
      self.assertEqual(row["request_s"], "" if row["warning_at_nudge"] == "True" else original["request_s"])
      if row["late_warning_s"]:
        self.assertGreater(float(row["late_warning_s"]), float(row["request_s"]))
        self.assertLessEqual(float(row["late_warning_s"]), 2.)
        self.assertEqual(row["persisted"], "True")
        self.assertGreater(int(row["overlap_frames"]), 0)
      else:
        self.assertEqual((row["persisted"], row["overlap_frames"]), ("", "0"))
      if row["request_s"] and float(row["gap_min"]) <= 2.:
        close[row["kind"], timing, mode] += 1
        overlaps[row["kind"], timing, mode] += int(float(row["gap_min"]) <= 0.)
        late_close[row["kind"], timing, mode] += int(bool(row["late_warning_s"]))
      if (timing == "fresh" and mode != "aligned") or (timing == "delay" and mode == "current"):
        old = reference[number, "delayed" if timing == "delay" else mode]
        for k in ("warning_at_nudge", "request_s", "late_warning_s", "persisted", "overlap_frames"):
          self.assertEqual(row[k], old[k])
    for name, stats in self.summary.items():
      self.assertEqual(close[name], stats["close"])
      self.assertEqual(overlaps[name], stats["overlap"])
      self.assertEqual(late_close[name], stats["late_close"])

  def test_improvements_and_regressions(self):
    # Counts in the order current, projected, intrusion, aligned.
    for kind, near, extra, late in (
      ("steady", [22, 5, 3, 2], [8, 9, 11, 7], [19, 15, 16, 16]),
      ("change", [4, 1, 1, 3], [23, 26, 61, 25], [4, 4, 31, 20]),
    ):
      for field, expected in (("close", near), ("extra_blocks", extra), ("late", late)):
        self.assertEqual([self.summary[kind, "burst", mode][field] for mode in td.MODES], expected)
    index = {(int(r["case"]), r["timing"], r["policy"]): r for r in self.examples}
    for number in (79, 82):
      self.assertEqual(index[number, "burst", "projected"]["request_s"], "")
      self.assertEqual(index[number, "burst", "aligned"]["request_s"], "0.5")
      self.assertEqual(index[number, "burst", "aligned"]["closest_s"], "0.5")
    self.assertEqual(index[79, "burst", "aligned"]["late_warning_s"], "0.6")
    self.assertEqual(index[82, "burst", "aligned"]["late_warning_s"], "")
    # The same total in the 300 ms steady group conceals swapped misses.
    for mode, expected in (("intrusion", {364, 467}), ("aligned", {41, 467})):
      actual = {n for (n, timing, policy), r in index.items() if timing == "delay" and policy == mode
                and r["kind"] == "steady" and r["request_s"] and float(r["gap_min"]) <= 2.}
      self.assertEqual(actual, expected)
    self.assertEqual(index[41, "delay", "aligned"]["late_warning_s"], "0.8")
    self.assertEqual(index[41, "burst", "aligned"]["request_s"], "")
