"""Synthetic provenance checks and independent replay ledger verification."""
from collections import Counter
from itertools import product
import unittest

import numpy as np

from openpilot.tools.corolla_sil import parallax_audit_stream as stream, parallax_guard as guard, parallax_guard_sil as sil
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


def series(code):
  return np.array([c != "0" for c in code])


class TestBridge(unittest.TestCase):
  def test_carry_one_no_renewal_or_imputed_observation(self):
    left = np.array([0, 1, -1, 2, -1, 5, -1, 7])
    right = np.array([0, 1, 1, 2, -1, 5, 5, 7])
    flags = series("01010000")
    active, origin = guard.bridge(flags, left, right)
    np.testing.assert_array_equal(active, series("01110000"))
    np.testing.assert_array_equal(origin, [0, 1, 1, 2, -1, 5, -1, 7])
    np.testing.assert_array_equal(flags, series("01010000"))
    self.assertEqual(left[2], -1)
    for k in range(1, 12):
      np.testing.assert_array_equal(stream.retain(active, origin, k), stream.retain(flags, left, k))
    for end in range(1, len(left)+1):
      a, b = guard.bridge(flags[:end], left[:end], right[:end])
      np.testing.assert_array_equal(a, active[:end])
      np.testing.assert_array_equal(b, origin[:end])

  def test_invalid(self):
    for left, right in (([0, 1], [0, 2]), ([0, -1], [0, 0]), ([0, 0], [0, 0]), ([0, 1], [0, 0]), ([0, 1], [0])):
      with self.assertRaises(ValueError):
        guard.bridge(series("11"), np.array(left), np.array(right))
    with self.assertRaises(ValueError):
      guard.bridge(np.array([1]), np.array([0]), np.array([0]))

  def test_delayed_schedule_cut_and_expiry(self):
    row = {"stamp": "0"*19+"1"+"0"*100, "blind": "0"*120}
    flags = sil.schedules(row, 17, 2)
    np.testing.assert_array_equal(np.flatnonzero(flags["stamp"]), [4])
    np.testing.assert_array_equal(np.flatnonzero(flags["guard"]), [4, 5])
    np.testing.assert_array_equal(np.flatnonzero(flags["hold"]), np.arange(4, 15))
    for gate in sil.schedules(row, 20, 2).values():
      self.assertFalse(gate.any())
    for start, delay in ((-1, 0), (40, 0), (0, -1), (0, sil.N)):
      with self.assertRaises(ValueError):
        sil.schedules(row, start, delay)


class TestEvidence(unittest.TestCase):
  def test_source_denominators_and_provenance(self):
    rows = read("parallax_guard_summary")
    summary = {(int(r["seq"]), r["rule"]): r for r in rows}
    old = {(int(r["seq"]), r["rule"]): r for r in read("parallax_audit_summary") if r["method"] == "plus" and r["case"] == "blocks"}
    self.assertEqual(len(summary), len(rows))
    self.assertEqual(len(summary), 27)
    expected = {}
    for row in read("parallax_guard_signals"):
      key = int(row["seq"])
      blind, stamp = (series(row[k]) for k in ("blind", "stamp"))
      self.assertFalse(blind[0] or stamp[0])
      self.assertEqual(len(stamp), len(blind))
      t = np.arange(len(stamp))
      right = t-(t % 40 >= 20)
      dup = t % 40 == 20
      self.assertFalse(stamp[dup].any())
      bridge = stamp | (dup & np.r_[False, stamp[:-1]])
      old_live, new_live = np.zeros_like(blind), np.zeros_like(stamp)
      for i in np.flatnonzero(blind):
        old_live[i:i+11] = True
      for i in np.flatnonzero(stamp):
        new_live[i:right[i]+11] = True
      for rule, gate, hold in (("blind", blind, old_live), ("stamp", stamp, new_live), ("guard", bridge, new_live)):
        r = summary[key, rule]
        if rule != "guard":
          for field in r.keys() & old[key, rule].keys():
            self.assertEqual(r[field], old[key, rule][field])
        self.assertEqual(int(r["frames"]), len(gate)-1)
        self.assertEqual(int(r["alert"]), gate.sum())
        self.assertEqual(int(r["held"]), hold.sum())
      for i in np.flatnonzero((blind != stamp) | (stamp != bridge) | (old_live != new_live)):
        expected[key, int(i)] = (row["blind"][i], row["stamp"][i], str(int(bridge[i])), str(int(old_live[i])), str(int(new_live[i])))
    changes = read("parallax_guard_changes")
    self.assertEqual(len(changes), len(expected))
    counts = Counter()
    lost = []
    for r in changes:
      key = int(r["seq"]), int(r["t"])
      self.assertEqual(expected.pop(key), tuple(r[k] for k in ("blind", "stamp", "guard", "blind_hold", "stamp_hold")))
      b, s, g = (int(r[k]) > 0 for k in ("blind", "stamp", "guard"))
      if r["ids"]:
        counts["won"] += s and not b
        counts["lost"] += b and not s
        counts["bridge"] += g and not s
        if b and not g:
          lost.append(key)
      counts["extra"] += g and not s and r["empty"] == "1"
    self.assertFalse(expected)
    self.assertEqual(counts, Counter(won=15, lost=22, bridge=17, extra=2))
    self.assertEqual(lost, [(19, i) for i in (*range(742, 747), 1028, 1029)])

  def test_sil_ledger_and_duplicate_schedules(self):
    signals = {int(r["seq"]): r for r in read("parallax_guard_signals")}
    for name, starts in (("sil", sil.STARTS), ("sensitivity", sil.STARTS[:2])):
      rows = read("parallax_guard_"+name)
      lookup = {(int(r["seq"]), int(r["start"]), int(r["delay"]), r["rule"]): r for r in rows if r["seq"] != "0"}
      self.assertEqual(len(rows), 8*len(starts) + (4 if name == "sensitivity" else 0))
      saved = {}
      for (key, start), delay in product(starts, (2, 5)):
        for rule, gate in sil.schedules(signals[key], start, delay).items():
          r = lookup.pop((key, start, delay, rule))
          self.assertEqual(int(r["active"]), gate.sum())
          stamp = np.flatnonzero(gate)[0] / 10.
          self.assertEqual(float(r["alert_s"]), stamp)
          self.assertEqual(float(r["wait_s"]), stamp)
          end = float(r["contact_s"] or 8.)
          self.assertEqual(int(r["waiting_ticks"]), sum(v for i, v in enumerate(np.repeat(gate, 2)[:-1]) if i/20 < end or i/20 == end == 8.))
          if r["contact_s"]:
            self.assertAlmostEqual(float(r["remain_m"]), 0.)
            self.assertTrue(r["impact_kph"])
            self.assertFalse(r["terminal_stop"])
          else:
            self.assertGreater(float(r["remain_m"]), 0.)
            self.assertFalse(r["impact_kph"])
          self.assertLessEqual(float(r["clear_min_kph"]), float(r["min_kph"]))
          metrics = {k: v for k, v in r.items() if k not in ("seq", "start", "rule", "delay")}
          self.assertEqual(saved.setdefault(gate.tobytes(), metrics), metrics)
      self.assertFalse(lookup)
      self.assertEqual(len(saved), len({r["run_id"] for r in rows if r["seq"] != "0"}))

  def test_delay_controls_and_retained_horizon(self):
    rows = read("parallax_guard_sensitivity")
    controls = {r["rule"]: r for r in rows if r["seq"] == "0"}
    self.assertEqual(set(controls), {"silent_20", "steady_20", "silent_30", "steady_30"})
    for speed in (20, 30):
      self.assertEqual(controls[f"silent_{speed}"]["waiting_ticks"], "0")
      self.assertEqual(controls[f"steady_{speed}"]["alert_s"], "0.0")
    self.assertEqual(controls["steady_20"]["terminal_stop"], "True")
    self.assertGreater(float(controls["steady_30"]["impact_kph"]), 13.)
    steady, = read("parallax_guard_control")
    self.assertEqual(int(steady["active"]), sil.EXTENDED)
    self.assertEqual(int(steady["waiting_ticks"]), 2*sil.EXTENDED-1)
    self.assertEqual(steady["previous_id"], controls["steady_20"]["run_id"])
    for field in ("rule", "stop_s", "remain_m", "terminal_stop"):
      self.assertEqual(steady[field], controls["steady_20"][field])
    self.assertFalse(steady["contact_s"] or steady["restart_s"])
    old = {r["run_id"]: r for r in rows if r["seq"] == "19" and r["stop_s"]}
    self.assertEqual(len(old), 4)
    signal, = (r for r in read("parallax_guard_signals") if r["seq"] == "19")
    self.assertEqual(sum(bool(r["contact_s"]) for r in old.values()), 1)
    for r in read("parallax_guard_extension"):
      prior = old.pop(r["previous_id"])
      self.assertLess(float(r["stop_s"]), float(r["restart_s"]))
      self.assertLess(float(r["restart_s"]), float(r["contact_s"]))
      self.assertLessEqual(float(r["contact_s"]), 13.)
      self.assertGreater(float(r["impact_kph"]), 0.)
      for field in ("seq", "start", "delay", "rule", "alert_s", "stop_s", "restart_s"):
        self.assertEqual(r[field], prior[field])
      for field in ("contact_s", "impact_kph"):
        if prior[field]:
          self.assertEqual(r[field], prior[field])
      regular = sil.schedules(signal, int(r["start"]), int(r["delay"]))[r["rule"]]
      extended = sil.schedules(signal, int(r["start"]), int(r["delay"]), length=sil.EXTENDED)[r["rule"]]
      np.testing.assert_array_equal(regular, extended[:sil.N])
      self.assertEqual(int(r["active"]), extended.sum())
    self.assertFalse(old)


if __name__ == "__main__":
  unittest.main()
