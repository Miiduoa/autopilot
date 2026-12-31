"""Desktop queued-deadline checks, original reproductions and paired failure cases."""
from collections import Counter, deque
import csv
from itertools import product
from pathlib import Path
import unittest
from unittest.mock import patch

from openpilot.tools.corolla_sil import turn_clearance as tc
from openpilot.tools.corolla_sil import turn_commit as cm
from openpilot.tools.corolla_sil import turn_visibility as tv


class TestCommit(unittest.TestCase):
  def setUp(self):
    blocked = self.enterContext(patch("requests.sessions.Session.request", side_effect=AssertionError("No network")))
    self.addCleanup(blocked.assert_not_called)

  def test_queued_deadline_independent_of_truth_line(self):
    for d, v, queue, speed in product((35., 40.), (0., 2., 4.), ((4.,) * 4, (0.,) * 4, (4., 4., 0., 0.)), (3., 4.)):
      start = tv.State(d, v, queue)
      for steps, margin in enumerate(cm.margins(start, speed, 47.8)):
        motion = tc.ts.Motion(v)
        motion.distance = d
        motion.queue = deque(queue)
        for i in range(35):
          motion.advance(speed if i < steps else 0.)
        self.assertEqual(motion.speed, 0.)
        self.assertAlmostEqual(margin, 42.3 - motion.distance)
      self.assertEqual(start, tv.State(d, v, queue))
    now, later = cm.margins(tv.State(36.8, 4., (4.,) * 4), 4., 48.)
    self.assertAlmostEqual(now, .1)
    self.assertAlmostEqual(later, -.3)
    with self.assertRaises(ValueError):
      cm.margins(tv.State(36.8, 4., ()), 4., 48.)

  def test_first_hit_only_after_delivery(self):
    pair = ((4, None), (6, 80.))
    self.assertEqual([t for t in range(4, 14) if cm.new_hit(pair, t, 48.)], [9, 10])
    for bad in (pair[:1], ((2, None), pair[1]), ((4, 82.), pair[1]), (pair[0], (6, None)), (pair[0], (6, 40.))):
      self.assertFalse(cm.new_hit(bad, 9, 48.))

  def test_uses_only_delivered_sight_at_checkpoint(self):
    for report in (None, 48., 84.):
      gate = cm.Budget(4., "reserve", lambda t, d: None, lambda t, d, report=report: report if t == 0 else 84.)
      gate.motion.distance = 36.8
      for i in range(5):
        gate.receive(i)
        self.assertIsNone(gate.shortage(i, 48.))
      gate.station = 48.
      gate.allow = 4
      gate.receive(5)
      self.assertEqual(gate.allow is None, report != 84.)
      self.assertEqual(gate.cancel, 5 if report != 84. else None)
      self.assertEqual(gate.reason, "sight" if report != 84. else "")
      for t in (6, 7):
        gate.receive(t)
      self.assertLess(gate.shortage(7, 48.) or 0., 0.)
      self.assertFalse(gate.reserve_veto(7, 48.))
      if report != 84.:
        self.assertIsNone(gate.allow)

  def test_original_three_withdrawals(self):
    grid = (("clean", "rolling", 6.5, 12.9, 2.48), ("later", "rolling", 4.5, 10.9, 2.48),
            ("later", "long", 6.5, 16.3, 1.92))
    for road, plan, offset, withdraw, past in grid:
      base, first, reserve, _, guard, timed = (cm.replay(4., road, plan, offset, "fixed", arm) for arm in (*cm.ARMS, "timed"))
      self.assertEqual((base["outcome"], base["withdraw_s"]), ("overrun", withdraw))
      self.assertAlmostEqual(base["gap_m"], -past)
      self.assertAlmostEqual(base["past_m"], past)
      self.assertAlmostEqual(first["withdraw_s"], withdraw - .2)
      self.assertEqual(first["outcome"], "overrun")
      self.assertEqual((reserve["outcome"], reserve["entry_s"], reserve["cause"]), ("signal_help", None, "sight"))
      self.assertGreaterEqual(reserve["now_m"], 0.)
      self.assertLess(reserve["next_m"], 0.)
      self.assertGreater(reserve["short_m"], 0.)
      self.assertAlmostEqual(reserve["margin_m"], reserve["gap_m"])
      for key in ("outcome", "margin_m", "withdraw_s"):
        self.assertEqual(guard[key], reserve[key])
        self.assertEqual(timed[key], reserve[key])

  def test_new_costs_and_first_hit_tradeoff(self):
    cases = [
      ("blink", None, "rolling", ("arrived", "overrun", "overrun", "arrived", "arrived", "arrived")),
      ("open", 10., "long", ("overrun", "signal_help", "signal_help", "overrun", "overrun", "signal_help")),
      ("open", None, "rolling", ("arrived", "arrived", "late", "late", "late", "late")),
      ("high", 4.5, "rolling", ("overrun",) * 6),
    ]
    for scene, offset, plan, expected in cases:
      results = [cm.replay(4., "later", plan, offset, scene, arm) for arm in (*cm.ARMS, "timed")]
      self.assertEqual(tuple(r["outcome"] for r in results), expected)
      if scene == "high":
        self.assertEqual(results[-1]["cause"], "pair")
        self.assertAlmostEqual(results[-1]["past_m"], 2.48)
      if scene == "blink":
        self.assertAlmostEqual(results[1]["withdraw_s"] - results[1]["blink_s"], .3)

  def test_conservative_estimated_line_can_miss_a_real_stop(self):
    first, timed = (cm.replay(3., "clean", "rolling", 5.5, "high", arm) for arm in ("reserve", "timed"))
    self.assertEqual((first["cause"], timed["cause"]), ("first", "pair"))
    self.assertEqual((first["withdraw_s"], timed["withdraw_s"]), (15.3, 15.5))
    self.assertAlmostEqual(first["margin_m"], .13)
    self.assertAlmostEqual(timed["past_m"], .75)


class TestCommitEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    def rows(name):
      path = Path(__file__).resolve().parents[3] / f"docs/altis/research/turn_{name}.csv"
      with path.open(newline="") as f:
        return list(csv.DictReader(f))
    cls.data = rows("commit")
    cls.timed = rows("commit_timed")
    cls.prior = rows("visibility_follow")

  def test_prior_all_rows_and_grid(self):
    baseline = [r for r in self.data if r["scene"] == "fixed" and r["arm"] == "follow"]
    self.assertEqual(len(baseline), 80)
    for row, old in zip(baseline, self.prior, strict=True):
      for key in ("v", "road", "plan", "offset", "release_s", "withdraw_s", "restop_s", "margin_m", "entry_s", "color"):
        self.assertEqual(row[key], old[key])
      self.assertEqual((row["outcome"], row["past_m"]), (old["after"], old["stall_m"]))
    self.assertEqual(len(self.data), 1280)
    expected = {(scene, str(v), road, plan, offset, arm)
                for scene, v, road, plan, arm in product(cm.SCENES, (3., 4.), tc.ty.ROADS, tc.PLANS, cm.ARMS)
                for offset in (("",) if scene in ("clear", "blink") else ("", *map(str, tc.OFFSETS)))}
    self.assertEqual({tuple(r[k] for k in ("scene", "v", "road", "plan", "offset", "arm")) for r in self.data}, expected)
    for r in self.data:
      if r["check_s"]:
        self.assertGreaterEqual(float(r["now_m"]), 0.)
        self.assertLess(float(r["next_m"]), 0.)
      if r["outcome"] == "overrun":
        self.assertEqual(r["color"], "G")
        self.assertAlmostEqual(float(r["gap_m"]), -float(r["past_m"]))

  def test_paired_results(self):
    def counts(scene, arm, traffic=True):
      return Counter(r["outcome"] for r in self.data if r["scene"] == scene and r["arm"] == arm and bool(r["offset"]) == traffic)
    self.assertEqual(counts("fixed", "follow"), {"signal_help": 52, "arrived": 15, "overrun": 3, "late": 2})
    self.assertEqual(counts("fixed", "single"), counts("fixed", "follow"))
    for arm in ("reserve", "guard", "early"):
      self.assertEqual(counts("fixed", arm), {"signal_help": 72})
      self.assertEqual(counts("fixed", arm, False), {"signal_help": 8})
    self.assertEqual(counts("open", "reserve"), {"signal_help": 63, "arrived": 6, "late": 3})
    self.assertEqual(counts("open", "reserve", False), {"arrived": 4, "late": 2, "signal_help": 2})
    self.assertEqual(counts("high", "reserve")["overrun"], 6)
    for arm in cm.ARMS:
      self.assertEqual(counts("clear", arm, False), {"arrived": 8})
      self.assertEqual(counts("blink", arm, False)["overrun"], 4 if arm in ("single", "reserve") else 0)

  def test_timed_counts_and_failure(self):
    self.assertEqual(len(self.timed), 32)
    self.assertEqual(sum(int(r["n"]) for r in self.timed), 256)
    for row in self.timed:
      self.assertEqual(int(row["n"]), 2 if row["traffic"] == "empty" else 18)
      self.assertEqual(sum(int(row[k]) for k in ("arrived", "signal_help", "overrun", "late", "contact")), int(row["n"]))
    for scene, traffic, expected in (("fixed", "car", (0, 72, 0, 0)), ("open", "car", (6, 63, 0, 3)),
                                     ("high", "car", (29, 33, 7, 3)), ("open", "empty", (4, 2, 0, 2)),
                                     ("blink", "empty", (8, 0, 0, 0)), ("clear", "empty", (8, 0, 0, 0))):
      group = [r for r in self.timed if (r["scene"], r["traffic"]) == (scene, traffic)]
      self.assertEqual(tuple(sum(int(r[k]) for r in group) for k in ("arrived", "signal_help", "overrun", "late")), expected)
