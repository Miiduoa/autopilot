"""Small 10 Hz NGSIM-shaped tracks. No external recordings or steering commands."""
import unittest
from unittest.mock import patch

import numpy as np

from openpilot.common.hardware import PC
from openpilot.tools.corolla_sil import traffic


def track(vehicle: int, lane: int, *, start=100, count=60, ahead=0., kind=2) -> np.ndarray:
  """Front centres advance 1.2 m per frame. The reference centre passes 250.5 m in frame 130."""
  a = np.zeros((count, 18))
  frames = np.arange(start, start + count)
  a[:, 0], a[:, 1], a[:, 2] = vehicle, frames, count
  a[:, 3] = 1_118_846_978_900 + 100 * frames
  a[:, 5] = (250.5 + 1.2 * (frames - 130) + ahead) / .3048
  a[:, 8:10] = (4. / .3048, 1.8 / .3048)
  a[:, 10], a[:, 11], a[:, 13] = kind, 12. / .3048, lane
  return a


def change(before=3, after=2) -> np.ndarray:
  a = track(3, before)
  a[30:, 13] = after
  return a


def raised(samples: tuple[bool, ...]) -> list[int]:
  return [i for i, value in enumerate(samples) if value]


class TestSelection(unittest.TestCase):
  def test_change_requires_adjacent_main_lanes_and_stable_history(self):
    self.assertEqual(traffic.events(change(4, 5)), [traffic.Event("change", 30, 4, 5)])
    for invalid in (change(3, 1), change(5, 6), change()[1:], change()[:-1]):
      self.assertEqual(traffic.events(invalid), [])
    for column, index, value in ((13, 0, 4), (13, 59, 1), (5, 2, 89.9 / .3048), (5, 35, 530.1 / .3048)):
      a = change()
      a[index, column] = value
      self.assertEqual(traffic.events(a), [])
    truck = change()
    truck[:, 10] = 3
    self.assertEqual(traffic.events(truck), [])

  def test_steady_both_sides_once_at_first_eligible_frame(self):
    a = track(10, 3, start=96, count=70)
    expected = [traffic.Event("steady", 34, 3, side) for side in (2, 4)]
    self.assertEqual(traffic.events(a), expected)
    self.assertEqual([case.direction for case in traffic.trials(a)], ["left", "right"])
    for vehicle, lane in ((11, 3), (10, 1), (10, 5)):
      self.assertEqual(traffic.events(track(vehicle, lane)), [])


class TestCorridor(unittest.TestCase):
  def test_signed_gap_and_inclusive_warning_bounds(self):
    self.assertAlmostEqual(traffic.gap(9., 4.), 5.)
    self.assertAlmostEqual(traffic.gap(-7.63, 4.), 3.)
    self.assertEqual(traffic.gap(1., 4.), -3.)
    for front in (-8.63, -traffic.LENGTH - 4., 6.):
      self.assertTrue(traffic.warning(front, 4.))
    for front in (-8.631, 6.001):
      self.assertFalse(traffic.warning(front, 4.))
    self.assertTrue(traffic.warning(-15., 4., 15.))  # corridor swept through between disjoint endpoints
    self.assertFalse(traffic.warning(-15., 4., 3.))

  def test_global_frame_alignment_hold_and_delay(self):
    ego = change()
    ego[10, 11] = 50.  # measured ft/s when blinker starts
    data = np.vstack((track(1, 2, start=107, count=1), track(2, 2, start=115, count=1),
                      ego, track(4, 2, start=130, count=1), track(5, 4)))
    case, = traffic.trials(data)
    self.assertEqual(case.direction, "left")
    self.assertAlmostEqual(case.speed, 15.24)
    self.assertTrue(all(len(seq) == 41 for seq in case.signals.values()))
    self.assertEqual(raised(case.signals["absent"]), [])
    self.assertEqual(raised(case.signals["current"]), [10, 11, 40])
    self.assertEqual(raised(case.signals["delayed"]), [0, 1, 16, 17])
    self.assertEqual(raised(case.signals["projected"]), [10, 11, 40])

  def test_projection_uses_past_relative_motion_of_same_vehicle(self):
    # Only the sixth observation has a 0.5 s baseline. Closing at 4 m/s
    # moves the rear vehicle from -16 to -8 m over the projected two seconds.
    offsets = np.linspace(-18., -16., 6)
    other = track(4, 2, start=110, count=6, ahead=offsets)
    full, = traffic.trials(np.vstack((change(), other)))
    self.assertFalse(any(full.signals["current"]))
    self.assertEqual(raised(full.signals["projected"]), [10, 11])
    short, = traffic.trials(np.vstack((change(), track(4, 2, start=111, count=5, ahead=offsets[1:]))))
    self.assertFalse(any(short.signals["projected"]))
    extended, = traffic.trials(np.vstack((change(), track(4, 2, start=110, count=7, ahead=np.r_[offsets, 0.]))))
    for policy in traffic.POLICIES:
      self.assertEqual(extended.signals[policy][:12], full.signals[policy][:12])
    self.assertEqual(raised(extended.signals["current"]), [12, 13])

  def test_score_window_distinct_from_observations_and_excludes_ego(self):
    empty, = traffic.trials(change())
    self.assertIsNone(empty.gap_min)  # ego is in target lane at and after the anchor
    self.assertFalse(any(empty.signals["current"]))
    a = np.vstack((change(), track(4, 2, start=114, count=1), track(5, 2, start=115, count=1, ahead=9.),
                   track(6, 2, start=115, count=1, ahead=-7.63)))
    before, = traffic.trials(a)
    after, = traffic.trials(np.vstack((a, track(7, 2, start=135, count=1, ahead=1., kind=3), track(8, 2, start=136, count=1))))
    self.assertEqual(before.signals, after.signals)
    assert after.gap_now is not None and before.gap_min is not None and after.gap_min is not None
    self.assertAlmostEqual(after.gap_now, 3.)
    self.assertAlmostEqual(before.gap_min, 3.)
    self.assertEqual(before.closest_s, .5)
    self.assertAlmostEqual(after.gap_min, -3.)
    self.assertEqual(after.closest_s, 2.5)
    self.assertEqual(after.closest_class, 3)

  @unittest.skipUnless(PC, "Desktop only")
  def test_nudge_at_frame_ten_and_late_alert(self):
    case, = traffic.trials(np.vstack((change(2, 3), track(4, 3, start=115, count=1))))
    with patch.object(traffic, "replay", wraps=traffic.replay) as replay:
      rows = {row["policy"]: row for row in traffic.run(case)}
    self.assertEqual(replay.call_count, 3)  # current and projected share an identical trace
    self.assertEqual(rows["absent"]["request_s"], .5)
    self.assertEqual(rows["delayed"]["request_s"], .5)
    self.assertEqual(rows["delayed"]["late_warning_s"], .8)
    for policy in ("current", "projected"):
      self.assertTrue(rows[policy]["warning_at_nudge"])
      self.assertIsNone(rows[policy]["request_s"])
