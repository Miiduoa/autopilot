"""Check the two reaction windows directly and replay independent slot histories."""
from collections import deque
from dataclasses import replace
from random import Random
from types import SimpleNamespace
import unittest

from openpilot.tools.corolla_sil import crossing_fresh_window as study, crossing_fresh_window_score as checks
from openpilot.tools.corolla_sil.test_crossing_fresh import fixture, sample


def frames(radii):
  point = sample().patches[0]
  return [fixture(i, 0, 0, patches=() if r is None else (replace(point, radius=r),)) for i, r in enumerate(radii)]


class TestWindows(unittest.TestCase):
  def check_clock(self, packets, delay):
    source = SimpleNamespace(capture=lambda i, d: packets[i], scene=SimpleNamespace(end=len(packets)-1))
    times = checks.events(packets)
    for cls, mode in ((study.Early, "early"), (study.Confirm, "confirm")):
      live = cls(source, delay)
      schedule = checks.schedule(mode, *times)
      self.assertIsInstance(live.pending, deque)
      for tick in range(2*len(packets)-1):
        live.at(tick, 1.)
        i = tick//2-delay
        self.assertEqual(i < live.until and i >= 0, i in schedule)
        invalid = any(j >= 0 and not packets[j].valid for j in (i, i-1))
        item = live.inputs[-1]
        if not isinstance(item, study.sim.Item):
          self.fail("Missing observer state")
        self.assertEqual(item.degraded, invalid or i in schedule)
      self.assertIsInstance(live.pending, deque)

  def test_waiting_does_not_identify_three_bad_positions(self):
    for n in range(1, 5):
      packets = frames([4.5, None, None]+[4.2]*n+[4.5]*19)
      self.assertEqual(checks.events(packets), ([1], [3], [5] if n >= 3 else []))
      for delay in (2, 5):
        self.check_clock(packets, delay)

  def test_still_disappearance_and_uncertain_metadata(self):
    packets = frames([4.5, None, None]+[4.5]*20)
    self.assertEqual(checks.events(packets), ([1], [], []))
    self.check_clock(packets, 5)
    packets = frames([4.5, None, None]+[4.2]*20)
    packets[2] = replace(packets[2], valid=False, cause="pose")
    self.assertEqual(checks.events(packets), ([1], [], []))
    self.check_clock(packets, 2)

  def test_lost_surface_behind_current_position(self):
    series = frames([4.5, None, None]+[4.2]*20)
    passed = [replace(p, header=replace(p.header, registered_cm=3000)) for p in series]
    self.assertEqual(checks.events(passed), ([], [], []))
    self.check_clock(passed, 2)

  def test_compare_past_only_to_reconstructed_windows(self):
    rng = Random(20270102)
    for _ in range(32):
      series = frames([rng.choice((4.5, 4.2, 4.1, 4.4, 3., 2.7, None, None)) for _ in range(60)])
      for i, packet in enumerate(series):
        if rng.random() < .07:
          series[i] = replace(packet, valid=False, cause="time")
      self.check_clock(series, rng.choice((2, 5)))
