"""Queue, packet causality, timeout, early cancellation and paired navigation regressions."""
from collections import Counter, deque
import csv
from itertools import product
from pathlib import Path
import unittest
from unittest.mock import patch

from openpilot.tools.corolla_sil import turn_clearance as tc
from openpilot.tools.corolla_sil import turn_commit as cm
from openpilot.tools.corolla_sil import turn_remaining as tr
from openpilot.tools.corolla_sil import turn_visibility as tv


class TestRemaining(unittest.TestCase):
  def setUp(self):
    network = self.enterContext(patch("requests.sessions.Session.request", side_effect=AssertionError("No network")))
    self.addCleanup(network.assert_not_called)

  def test_entry_projection_with_pending_commands(self):
    for speed, v, queue in product((3., 4.), (0., 2., 4.), ((0.,) * 4, (4., 0., 0., 2.), (3.,) * 4)):
      motion = tc.ts.Motion(v)
      motion.distance = 39.
      motion.queue = deque(queue)
      expected = 0
      while motion.distance <= 43.5 + 1e-8:
        motion.advance(speed)
        expected += 1
      self.assertEqual(tr.entry_ticks(tv.State(39., v, queue), speed, 48.), expected)
    # 0.4 s queue + sqrt(2) seconds from rest at 2 m/s², rounded up.
    self.assertEqual(tr.entry_ticks(tv.State(41., 0., (0.,) * 4), 4., 47.5), 19)
    with self.assertRaises(ValueError):
      tr.entry_ticks(tv.State(41., 0., ()), 4., 47.5)

  def test_agreeing_delivered_deadlines(self):
    m = tr.Message
    a, b = m(12, 40, True), m(14, 38, True)
    self.assertEqual([t for t in range(12, 21) if tr.countdown((a, b), t) == 52], [17, 18])
    for bad in ((a,), (a, a), (b, a), (a, m(14, 39, True)), (a, m(14, 38, False)), (m(12, 40, False), b)):
      self.assertIsNone(tr.countdown(bad, 17))
    for arm in ("old", "bad"):
      self.assertIsNone(tr.countdown(tuple(tr.broadcast(t, 0., 5.2, arm) for t in (12, 14)), 17))
    self.assertEqual(tr.countdown(tuple(tr.broadcast(t, 0., 5.29, "valid") for t in (12, 14)), 17), 52)

  def test_shortening_is_unknown_until_notified(self):
    for tick in range(144, 158, 2):
      self.assertEqual(tr.broadcast(tick, 14.25, 16.5, "slow"), tr.broadcast(tick, 14.25, 20.25, "valid"))
    self.assertEqual(tr.broadcast(158, 14.25, 16.5, "slow"), tr.Message(158, 7, True))
    self.assertEqual(tr.broadcast(158, 14.25, 20.25, "ghost"), tr.Message(158, 7, True))
    with self.assertRaises(ValueError):
      tr.broadcast(157, 14.25, 16.5, "slow")

  def test_veto_restores_stop_and_requires_positive_reserve(self):
    for tick, spare, expected in ((25, 0, "brake"), (25, 1, "go"), (60, 0, "handoff")):
      gate = tr.Restart(4., lambda t, d: None, lambda t, d: 84., "clock")
      gate.stop, gate.station = 0, 47.5
      gate.motion.distance = 41.
      gate.motion.speed = 0.
      gate.motion.queue = deque([0.] * 4)
      newest = (tick - 3) // 2 * 2
      for capture in (newest - 2, newest):
        gate.seen.append(tc.ts.Packet(capture, ((47.5, True),)))
        gate.recent.append((capture, None))
        gate.views[capture] = tv.Sight(capture, 41., 84.)
        gate.radio.append(tr.Message(capture, tick + 19 + spare - capture, True))
      self.assertEqual(gate.act(tick, 0., 47.5), expected)
      self.assertEqual(gate.stop, None if spare else 0)
      self.assertEqual(gate.release, tick if spare else None)
      self.assertEqual(gate.allow, gate.release)

  def test_stopped_but_not_yet_handed_off(self):
    base = tr.replay(4., "later", "rolling", None, "base")
    self.assertEqual((base["withdraw_s"], base["release_s"], base["end_s"]), (10.4, 12.7, 13.75))
    self.assertAlmostEqual(base["entry_s"], 13.8874007874)
    valid = tr.replay(4., "later", "rolling", None, "valid")
    self.assertEqual((valid["try_s"], valid["bound_s"], valid["need_s"]), (12.7, 13.7, 1.5))
    self.assertEqual((valid["outcome"], valid["release_s"]), ("signal_help", None))
    for arm, result in (("base", "arrived"), ("edge", "signal_help"), ("valid", "arrived")):
      self.assertEqual(tr.replay(4., "later", "extra", None, arm)["outcome"], result)

  def test_delayed_revisions_and_false_cancellations(self):
    soon, slow = (tr.replay(4., "later", "brief", None, m) for m in ("soon", "slow"))
    self.assertEqual((soon["release_s"], slow["release_s"]), (14.9, 14.9))
    self.assertEqual((soon["withdraw_s"], slow["withdraw_s"]), (15.5, 16.1))
    self.assertEqual((soon["outcome"], slow["outcome"]), ("signal_help", "late"))
    self.assertAlmostEqual(soon["margin_m"], 1.28)
    self.assertAlmostEqual(slow["past_m"], .88)
    ghost = tr.replay(4., "later", "long", None, "ghost")
    for key in ("try_s", "need_s", "bound_s", "release_s", "withdraw_s", "cause", "entry_s", "past_m"):
      self.assertEqual(ghost[key], slow[key])
    self.assertEqual((ghost["color"], ghost["outcome"]), ("G", "overrun"))

  def test_baseline_unmodified(self):
    for plan, offset in product(tc.PLANS, (None, 0., 2.5, 10.)):
      old = cm.replay(4., "later", plan, offset, "open", "timed")
      new = tr.replay(4., "later", plan, offset, "base")
      for key in new.keys() & old.keys() - {"scene", "arm"}:
        self.assertEqual(new[key], old[key])

  def test_wait_preserves_queued_speed_and_costs_time(self):
    later = tr.replay(4., "later", "brief", None, "slow_wait")
    self.assertEqual((later["try_s"], later["release_s"], later["withdraw_s"], later["restop_s"]), (14.9, 15.9, 16.1, 16.7))
    self.assertAlmostEqual(later["margin_m"], 1.92)
    self.assertEqual(tr.replay(3., "clean", "long", 1.5, "valid")["outcome"], "arrived")
    self.assertEqual(tr.replay(3., "clean", "long", 1.5, "valid_wait")["outcome"], "signal_help")


class TestRemainingEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    directory = Path(__file__).resolve().parents[3] / "docs/altis/research"
    with (directory / "turn_remaining.csv").open(newline="") as f:
      cls.rows = list(csv.DictReader(f))
    with (directory / "turn_commit_timed.csv").open(newline="") as f:
      cls.previous = [r for r in csv.DictReader(f) if r["scene"] == "open"]

  def test_grid_and_archived_baseline(self):
    grid = set()
    for scene, arms in (("rolling", tr.PRIMARY), ("long", (*tr.PRIMARY, "ghost", "ghost_wait")),
                        ("brief", tr.SHORT), ("middle", tr.SHORT), ("extra", ("base", "edge", "valid", "valid_wait"))):
      offsets = ("", *map(str, tc.OFFSETS if scene in ("rolling", "long") else (0., 1.5, 2.5, 10.)))
      grid.update(product((scene,), ("3.0", "4.0"), tc.ty.ROADS, offsets, arms))
    self.assertEqual(len(self.rows), 1160)
    self.assertEqual({tuple(r[k] for k in ("scene", "v", "road", "offset", "arm")) for r in self.rows}, grid)
    for prior in self.previous:
      rows = [r for r in self.rows if r["arm"] == "base" and r["scene"] == prior["plan"] and r["v"] == prior["v"]
              and bool(r["offset"]) == (prior["traffic"] == "car")]
      self.assertEqual(len(rows), int(prior["n"]))
      counts = Counter(r[key] for r in rows for key in ("cause", "outcome"))
      for key in ("arrived", "signal_help", "overrun", "late", "contact", "pair", "first", "sight", "lamp"):
        self.assertEqual(counts[key], int(prior[key]))

  def test_restarts_and_actual_outcomes(self):
    for row in self.rows:
      self.assertFalse(row["contact_s"])
      if row["release_s"]:
        self.assertTrue(row["try_s"])
        delay = float(row["release_s"]) - float(row["try_s"])
        self.assertGreaterEqual(delay + 1e-8, 1. if row["arm"].endswith("_wait") else 0.)
      if row["outcome"] == "signal_help":
        self.assertEqual((row["entry_s"], row["color"]), ("", "-"))
      elif row["outcome"] == "late":
        self.assertGreaterEqual(float(row["entry_s"]), float(row["end_s"]))
        self.assertEqual(row["color"], "Y")
      else:
        self.assertEqual(row["color"], "G")
        self.assertLess(float(row["entry_s"]), float(row["end_s"]))
      if row["past_m"] and row["cause"] == "clock":
        self.assertAlmostEqual(float(row["past_m"]), -float(row["gap_m"]))

  def test_usable_countdown_and_no_duration(self):
    def outcomes(arm):
      return {(r["scene"], r["v"], r["road"], r["offset"]): r["outcome"] for r in self.rows
              if r["scene"] in ("rolling", "long") and r["arm"] == arm}
    base = outcomes("base")
    self.assertEqual(len(base), 80)
    valid = outcomes("valid")
    self.assertEqual(Counter((before, valid[key]) for key, before in base.items()),
                     {("arrived", "arrived"): 10, ("late", "signal_help"): 5, ("signal_help", "signal_help"): 65})
    self.assertEqual(outcomes("bias"), base)
    for arm in ("hold", "old", "bad"):
      self.assertEqual(Counter(outcomes(arm).values()), {"signal_help": 80})
    self.assertEqual(Counter(outcomes("edge").values()), {"signal_help": 76, "arrived": 4})
    self.assertEqual(Counter(outcomes("valid_wait").values()), {"signal_help": 72, "arrived": 8})

  def test_clock_failures_and_cost_of_waiting(self):
    def counts(scene, arm, empty=False):
      return Counter(r["outcome"] for r in self.rows if r["scene"] == scene and r["arm"] == arm and (not empty or not r["offset"]))
    for arm in ("base", "plan", "bias", "slow", "edge"):
      self.assertEqual(counts("brief", arm, True), {"late": 4})
    for arm in ("soon", "valid", "slow_wait"):
      self.assertEqual(counts("brief", arm), {"signal_help": 20})
    self.assertEqual(counts("long", "ghost", True), {"overrun": 3, "arrived": 1})
    self.assertEqual(counts("long", "ghost_wait"), {"signal_help": 40})
    self.assertEqual(counts("middle", "base"), {"arrived": 8, "late": 1, "signal_help": 11})
    self.assertEqual(counts("middle", "valid"), {"arrived": 4, "signal_help": 16})
    self.assertEqual(counts("extra", "valid"), {"arrived": 6, "signal_help": 14})
    self.assertEqual(counts("extra", "valid_wait"), {"arrived": 2, "signal_help": 18})
