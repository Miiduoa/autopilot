"""Audit the paired SIL data without images, weights or a built openpilot checkout."""
import csv
from itertools import product
import math
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[3] / "docs/altis/research"
KEY = ("seq", "source", "mode", "policy", "offset", "plant")
SOURCES = ("square", "faster")
POLICIES = ("sticky", "expire", "zone")
PLANTS = ("nominal", "slow")
OFFSETS = ("0", "12", "24", "36")
SEQS = ("16", "17")
CONTROLS = ("empty", "spike", "persistent", "side")


def read(name):
  with (ROOT / f"crowd{name}.csv").open(newline="") as f:
    rows = list(csv.DictReader(f))
  index = {tuple(row[k] for k in KEY): row for row in rows}
  if not rows or len(index) != len(rows) or any(None in row or None in row.values() for row in rows):
    raise ValueError(f"Malformed or duplicate crowd evidence {name}")
  return index


class TestCrowdEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.base, cls.controls, cls.faults, cls.brief = map(read, ("", "_controls", "_faults", "_brief"))
    cls.live = read("_live")
    cls.rows = cls.base | cls.controls | cls.faults | cls.brief | cls.live

  def test_grid(self):
    expected = set(product(SEQS, SOURCES, ("all", "matched"), POLICIES, OFFSETS, PLANTS))
    expected.update(product(SEQS, ("none",), ("blind",), ("sticky",), OFFSETS, PLANTS))
    expected.update(product(SEQS, ("truth",), ("ideal",), POLICIES, OFFSETS, PLANTS))
    self.assertEqual(self.base.keys(), expected)
    self.assertEqual(self.controls.keys(), set(product(("0",), ("synthetic",), CONTROLS, POLICIES, ("24",), PLANTS)))
    self.assertEqual(self.faults.keys(), set(product(SEQS, SOURCES, ("outage", "silent"), ("zone",), OFFSETS[2:], PLANTS)))
    expected = set(product(SEQS, SOURCES, ("all",), ("brief",), OFFSETS, PLANTS))
    expected.update(product(("0",), ("synthetic",), CONTROLS, ("brief",), ("24",), PLANTS))
    expected.update(product(("0",), ("synthetic",), ("hidden",), (*POLICIES, "brief"), ("24",), PLANTS))
    self.assertEqual(self.brief.keys(), expected)
    expected = set(product(SEQS, SOURCES, ("all",), ("live",), OFFSETS, PLANTS))
    expected.update(product(SEQS, ("truth",), ("ideal",), ("live",), OFFSETS, PLANTS))
    self.assertEqual(self.live.keys(), expected)
    self.assertEqual(len(self.rows), 408)

  def test_reselection_only_affects_passed_boundaries(self):
    unchanged = 0
    for (seq, source, mode, _, offset, plant), r in self.live.items():
      base = self.base[seq, source, mode, "zone", offset, plant]
      self.assertEqual(r["wait_s"], base["wait_s"])
      if int(base["passed_ticks"]) == 0:
        self.assertEqual(base | {"policy": "live"}, r)
        unchanged += 1
    self.assertGreater(unchanged, 0)
    self.assertLess(unchanged, len(self.live))

  def test_recorded_counterexamples_and_paired_outcomes(self):
    for policy, expected in {
      "sticky": (12, 4, 16, 0), "expire": (12, 5, 15, 0), "zone": (14, 2, 8, 8),
      "brief": (14, 2, 8, 8), "live": (12, 4, 8, 8),
    }.items():
      rows = [r for r in self.rows.values() if r["policy"] == policy and r["mode"] == "all"]
      hit = [float(r["impact_kph"]) for r in rows if r["contact_s"]]
      held = sum(r["terminal_stop"] == "True" for r in rows)
      resumed = sum(bool(r["restart_s"]) and r["terminal_stop"] == "False" for r in rows)
      self.assertEqual((sum(v > 0. for v in hit), hit.count(0.), held, resumed), expected)
    case = ("expire", "36", "slow")
    self.assertEqual(self.base["16", "faster", "all", *case]["contact_id"], "24")
    self.assertEqual(self.base["16", "faster", "matched", *case]["terminal_stop"], "True")
    self.assertEqual(float(self.base["16", "truth", "ideal", "zone", "0", "nominal"]["release_s"]), .5)
    self.assertEqual(self.live["16", "truth", "ideal", "live", "0", "nominal"]["releases"], "0")

  def test_clock_and_no_post_contact_credit(self):
    for (seq, _, mode, _, offset, _), r in self.rows.items():
      end = float(r["end_s"])
      self.assertEqual(float(r["horizon_s"]), {"0": 12., "16": 20.8, "17": 14.4}[seq])
      self.assertTrue(0 < end <= float(r["horizon_s"]))
      self.assertAlmostEqual(float(r["advanced_m"]), float(r["end_front"]) + int(offset), places=4)
      self.assertTrue(0 <= float(r["advanced_m"]) <= 10. * end)
      for key in ("wait_s", "release_s", "stop_s", "restart_s"):
        self.assertTrue(not r[key] or 0 <= float(r[key]) <= end)
      self.assertEqual(bool(r["wait_s"]), int(r["waiting_ticks"]) > 0)
      self.assertEqual(bool(r["release_s"]), int(r["releases"]) > 0)
      self.assertTrue(0 <= int(r["occupied_restarts"]) <= int(r["restarts"]))
      self.assertEqual(bool(r["restart_s"]), int(r["restarts"]) > 0)
      if r["restart_s"]:
        self.assertLess(float(r["stop_s"]), float(r["restart_s"]))
      self.assertEqual(bool(r["stop_s"]), bool(r["stop_front_m"]))
      self.assertTrue(0 <= float(r["peak_decel"]) < 10.)
      self.assertLessEqual(int(r["waiting_ticks"]) + int(r["passed_ticks"]), 1 + math.floor(20 * end + 1e-6))
      slots = int(r["delivery_slots"])
      self.assertEqual(slots, math.floor((round(end, 5) * 1000. - 150. + 1e-6) / 100.) + 1)
      self.assertEqual(int(r["invalid"]), max(0, slots - 30) if mode == "outage" else 0)
      self.assertIn(r["contact"], ("True", "False"))
      for key in ("contact_s", "contact_id", "contact_ids", "contact_type", "impact_kph"):
        self.assertEqual(bool(r[key]), r["contact"] == "True")
      if r["contact"] == "True":
        self.assertEqual(r["contact_s"], r["end_s"])
        self.assertEqual(r["terminal_stop"], "")
        self.assertIn(r["contact_type"], ("front", "side", "overlap", "corner", "rear"))
        self.assertEqual(int(r["contact_id"]), min(map(int, r["contact_ids"].split("+"))))
        self.assertTrue(0 <= float(r["impact_kph"]) <= 31.)
      else:
        self.assertEqual(r["end_s"], r["horizon_s"])
        self.assertIn(r["terminal_stop"], ("True", "False"))
        if r["terminal_stop"] == "True":
          self.assertLessEqual(float(r["stop_s"]), end - .5)

  def test_paired_observations_and_outages(self):
    streams = {}
    comparisons = {}
    for (seq, source, mode, _, offset, plant), r in self.rows.items():
      count = int(r["observations"])
      key = seq, source, mode, r["delivery_slots"]
      self.assertEqual(streams.setdefault(key, count), count)
      if mode == "blind":
        self.assertEqual(count, 0)
        self.assertFalse(r["wait_s"])
      if mode in ("outage", "silent"):
        key = seq, source, offset, plant
        self.assertEqual(comparisons.setdefault(key, count), count)
        self.assertGreater(int(r["delivery_slots"]), 30)
        if mode == "outage":
          self.assertFalse(r["release_s"] and float(r["release_s"]) >= 3.15)
    for (seq, source, mode, slots), count in streams.items():
      if mode == "matched" and (seq, source, "all", slots) in streams:
        self.assertLessEqual(count, streams[seq, source, "all", slots])

  def test_post_hoc_empty_stream_probe_and_fault_replays(self):
    with (ROOT / "crowd_health.csv").open(newline="") as f:
      rows = list(csv.DictReader(f))
    self.assertEqual(len(rows), 4)
    self.assertEqual({(r["seq"], r["source"]) for r in rows}, set(product(SEQS, SOURCES)))
    for r in rows:
      self.assertEqual(int(r["frames"]), 209 if r["seq"] == "16" else 145)
      self.assertEqual(int(r["onsets"]), int(r["frames"]) - 18)
      self.assertEqual(r["same_as_outage_3s"], "True")
      self.assertEqual(r["same_as_baseline"], "True")
      self.assertEqual(int(r["marked"]) + int(r["one_left_flagged"]), 0)
    self.assertEqual(sum(int(r["all_lost_flagged"]) for r in rows), 584)
    for (_, _, mode, _, _, _), r in self.faults.items():
      if mode == "outage":
        self.assertEqual((r["terminal_stop"], r["releases"]), ("True", "0"))
      else:
        self.assertEqual(float(r["release_s"]), 4.25)
        self.assertGreater(float(r["impact_kph"]), 0.)
    self.assertEqual(sum(int(r["occupied_restarts"]) for r in self.faults.values()), 4)

  def test_ghost_vs_real_person_identical_measurements(self):
    for policy, plant in product((*POLICIES, "brief"), PLANTS):
      group = {mode: self.rows["0", "synthetic", mode, policy, "24", plant] for mode in (*CONTROLS, "hidden")}
      self.assertTrue(all(not group[m]["contact_s"] for m in CONTROLS))
      self.assertFalse(group["empty"]["wait_s"])
      self.assertEqual(group["persistent"]["terminal_stop"], "True")
      for mode in ("spike", "hidden"):
        self.assertEqual(group[mode]["observations"], "1")
        self.assertEqual(float(group[mode]["wait_s"]), 1.15)
      self.assertEqual(group["spike"]["release_s"], group["hidden"]["release_s"])
      self.assertEqual(group["spike"]["terminal_stop"], "True" if policy == "sticky" else "False")
      self.assertEqual(group["hidden"]["contact"], "False" if policy == "sticky" else "True")
      if policy == "sticky":
        self.assertEqual(group["spike"]["advanced_m"], group["hidden"]["advanced_m"])
