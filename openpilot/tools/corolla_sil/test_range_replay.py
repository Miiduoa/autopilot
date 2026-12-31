import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from openpilot.common.hardware import PC
from openpilot.tools.corolla_sil.range_replay import IDEAL, MISS, MOTIONS, Feed, RangeGate, evaluate, load, schedules
from openpilot.tools.corolla_sil.yielding import Reading


class TestSchedules(unittest.TestCase):
  def test_mask_preserves_only_hits(self):
    trace = ((1., .75, .25), *MISS[1:])
    with tempfile.TemporaryDirectory() as directory:
      path = Path(directory) / "sample.npz"
      np.savez(path, test=trace, perfect=IDEAL)
      traces = load(path)
    self.assertEqual(traces, {"test": trace, "perfect": IDEAL})
    groups = schedules(traces)
    self.assertEqual(sum(map(len, groups.values())), 13)  # per plant
    for scene in ("walker", "curb"):
      self.assertEqual(groups[scene, trace], [("test", "residual")])
      self.assertEqual(groups[scene, (IDEAL[0], *MISS[1:])], [("test", "mask")])
      self.assertEqual(groups[scene, MISS], [("", "miss")])
      self.assertEqual(groups[scene, IDEAL], [("", "ideal"), ("perfect", "mask"), ("perfect", "residual")])
    self.assertEqual(groups["empty", MISS], [("", "empty")])

  def test_rejects_malformed_schedules(self):
    with tempfile.TemporaryDirectory() as directory:
      path = Path(directory) / "sample.npz"
      np.savez(path)
      with self.assertRaises(ValueError):
        load(path)
      bad_rows = ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.), (.5, 1., 0.), (1., 1., np.nan), (1., np.inf, 0.))
      for trace in [IDEAL[:-1], np.zeros((80, 3), dtype=int), *((row, *MISS[1:]) for row in bad_rows)]:
        np.savez(path, bad=trace)
        with self.assertRaises(ValueError):
          load(path)


class TestFeed(unittest.TestCase):
  def test_depth_and_lateral_coordinates(self):
    feed = Feed(MOTIONS["walker"], ((1., 1.1, .35), *MISS[1:]))
    reading = feed.sample(0, 9.)
    assert reading is not None
    self.assertAlmostEqual(reading.near, 37.2 + .1 * (37.5 - 9. + 1.5))
    self.assertAlmostEqual(reading.y, -6.9 - .35)
    self.assertIsNone(feed.sample(0, 37.5))  # outside the synthetic field of view
    self.assertIsNone(feed.sample(100, 9.))
    self.assertIsNone(Feed(None, IDEAL).sample(0, 0.))
    for ms in (-100, 50, 8000):
      with self.assertRaises(ValueError):
        feed.sample(ms, 0.)

  def test_capture_pose_delay_and_unique_deliveries(self):
    feed = Feed(MOTIONS["walker"], IDEAL)
    with patch.object(feed.gate, "update", wraps=feed.gate.update) as update:
      for ms in range(0, 9000, 50):
        feed.step(ms, ms / 1000., 9. - ms / 1000.)
      self.assertEqual(update.call_count, 80)
      for i, call in enumerate(update.call_args_list):
        reading, x, v = call.args
        self.assertEqual(reading.ms, 100 * i)
        self.assertAlmostEqual(x, i / 10.)
        self.assertAlmostEqual(v, 9. - i / 10.)
    self.assertEqual(feed.deliveries, [(ms, True) for ms in range(150, 8051, 100)])
    self.assertFalse(feed.pending)
    with self.assertRaises(ValueError):
      feed.step(8950, 0., 0.)

  def test_final_observation_is_delayed_then_never_repeated(self):
    feed = Feed(MOTIONS["walker"], (*MISS[:-1], (1., 1., 2.58)))
    for ms in range(0, 8050, 50):
      self.assertIsNone(feed.step(ms, 0., 0.))
    self.assertEqual(len(feed.deliveries), 79)
    for ms in range(8050, 20000, 50):
      self.assertEqual(feed.step(ms, 0., 0.), 37.2)
    self.assertEqual([ms for ms, seen in feed.deliveries if seen], [8050])
    self.assertEqual(len(feed.deliveries), 80)

  def test_velocity_fit_is_causal_and_restarts_after_miss(self):
    original, trend = RangeGate(), RangeGate(velocity="trend")
    for i in range(9):
      for gate in (original, trend):
        gate.update(Reading(100 * i, 37.2, -5. + .15 * i, 1.2), 0., 7.)
        if i:
          self.assertAlmostEqual(gate.lateral_speed(), 1.5)
    self.assertEqual((len(original.history), len(trend.history)), (2, 6))
    for gate in (original, trend):
      gate.update(Reading(900, 37.2, -3.8, 1.2), 0., 7.)
    self.assertEqual(original.lateral_speed(), 0.)
    expected = np.polyfit(np.arange(.4, 1., .1), list(trend.history), 1)[0]
    self.assertAlmostEqual(trend.lateral_speed(), expected)
    trend.update(None, 0., 7.)
    trend.update(Reading(1100, 37.2, 2., 1.2), 0., 7.)
    with self.assertRaises(ValueError):
      trend.lateral_speed()
    trend.update(Reading(1200, 37.2, 1.8, 1.2), 0., 7.)
    self.assertAlmostEqual(trend.lateral_speed(), -2.)

  def test_combination_preserves_either_conflict(self):
    with self.assertRaises(ValueError):
      RangeGate(velocity="guess")
    # At 5 m the earliest predicted arrival is 0.60 s. A very fast
    # velocity can place the entire crossing before that time.
    for ys, expected in (((-3., -3.3, -3.2), [5., None, 5.]), ((-3.8, -3., -3.1), [None, 5., 5.])):
      results = []
      for velocity in ("pair", "trend", "both"):
        gate = RangeGate(velocity=velocity)
        for i, y in enumerate(ys):
          self.assertIsNone(gate.hold)
          gate.update(Reading(100 * i, 5., y, 1.2), 0., 7.)
        results.append(gate.hold)
      self.assertEqual(results, expected)

  def test_underestimate_can_place_conflict_behind_bumper(self):
    feed = Feed(MOTIONS["walker"], (*IDEAL[:57], (1., .5, 0.), *MISS[58:]))
    before = feed.sample(5600, 36.)
    after = feed.sample(5700, 36.)
    assert before is not None and after is not None
    self.assertLess(abs(after.y), after.bound)
    self.assertAlmostEqual(before.near, 37.2)
    self.assertAlmostEqual(after.near, 35.7)
    # Preserve the measurement counterexample independently of future policy fixes.
    self.assertLess(after.near, 36.)
    self.assertGreater(before.near, 36.)

  def test_rate_estimation_and_clearance_reset_on_miss(self):
    gate = RangeGate()
    gate.update(Reading(0, 37.2, -3., 1.2), 0., 7.)
    self.assertIsNone(gate.hold)
    gate.update(Reading(100, 37.2, -2.94, 1.2), 0., 7.)
    self.assertEqual(gate.hold, 37.2)
    for ms in range(200, 1000, 100):
      gate.update(None if ms == 400 else Reading(ms, 37.2, -3., 1.2), 0., 7.)
      self.assertEqual(gate.hold, 37.2)
    gate.update(Reading(1000, 37.2, -3., 1.2), 0., 7.)
    self.assertIsNone(gate.hold)
    with self.assertRaises(ValueError):
      gate.update(Reading(1050, 37.2, -3., 1.2), 0., 7.)


@unittest.skipUnless(PC, "Desktop SIL only")
class TestRangeLoop(unittest.TestCase):
  def test_contact_truncates_observations_and_terminal_metrics(self):
    row = evaluate("walker", "nominal", MISS)
    self.assertEqual(row["contact_actor"], "A")
    self.assertGreater(row["impact_kph"], 0.)
    self.assertEqual(row["deliveries"], 0)
    self.assertEqual(row["delivery_slots"], sum(ms / 1000. <= row["contact_s"] for ms in range(150, 8051, 100)))
    self.assertLess(row["delivery_slots"], 80)
    for key in ("delivery_s", "hold_at_cutoff", "yield_at_cutoff", "terminal_stop", "cleared_zone"):
      self.assertIsNone(row[key])

  def test_walker_ideal(self):
    row = evaluate("walker", "nominal", IDEAL)
    self.assertIsNone(row["contact_s"])
    self.assertEqual(row["deliveries"], 80)
    self.assertEqual((row["delivery_s"], row["last_delivery_s"]), (.15, 8.05))
    self.assertLess(row["changed_s"], row["stop_s"])
    self.assertLess(row["stop_s"], row["restart_s"])
    self.assertLess(row["restart_s"], row["crossing_s"])
    self.assertFalse(row["hold_at_cutoff"])
    self.assertTrue(row["cleared_zone"])
