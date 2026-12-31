"""Verify the transport boundary and fallback of the R44 desktop-only study."""
from itertools import product
from types import SimpleNamespace
import unittest

from openpilot.tools.corolla_sil import crossing_body, crossing_rays, crossing_restore as sim, crossing_restore_repeat as repeat
from openpilot.tools.corolla_sil import crossing_station
from openpilot.tools.corolla_sil.test_crossing_passage_loss import sample


class TestRecovery(unittest.TestCase):
  def test_half_open_cut_and_exact_restoration(self):
    full = sample()
    empty = sim.loss.remove(full)
    source = SimpleNamespace(capture=lambda i, x: full, scene=SimpleNamespace(end=350))
    for length in (0, 1, 5, 6, 30, None):
      base = sim.Interrupted(source, length)
      tested = sim.Status(source, length)
      for i in range(351):
        fresh = i < 150 or (length is not None and i >= 150+length)
        reading = base.capture(i, 5.)
        self.assertEqual(reading, full if fresh else empty)
        self.assertEqual(tested.capture(i, 5.), sim.Packet(reading.original, reading.patches, fresh))
    for invalid in (-1, False, 1.5):
      with self.assertRaises(ValueError):
        sim.Status(source, invalid)
      with self.assertRaises(ValueError):
        sim.Status(source, 1, cut=invalid)
    shifted = sim.Status(source, 10, cut=191)
    self.assertEqual([i for i in range(351) if not shifted.capture(i, 0.).valid], list(range(191, 201)))

  def test_valid_empty_is_distinct_from_unavailable(self):
    # The same payload is transmitted in all slots. Only the freshness status changes.
    empty = sim.loss.remove(sample())
    missing = {2, 4, 5, 12}

    def capture(i, x):
      return sim.Packet(empty.original, empty.patches, i not in missing)

    source = SimpleNamespace(capture=capture, scene=SimpleNamespace(end=20))
    for delay in (2, 5):
      live = sim.Live(source, delay)
      for tick in range(41):
        live.at(tick, 0.)
        i = tick//2-delay
        item = live.inputs[-1]
        if not isinstance(item, sim.Item):
          self.fail("Missing degradation state")
        self.assertIs(item.degraded, i in missing or i-1 in missing)

  def test_cannot_assume_status_from_missing_patches(self):
    empty = sim.loss.remove(sample())
    source = SimpleNamespace(capture=lambda i, x: empty, scene=SimpleNamespace(end=5))
    live = sim.Live(source, 2)
    for tick in range(4):
      live.at(tick, 0.)
    with self.assertRaises(TypeError):
      live.at(4, 0.)

  def test_stale_only_overwrites_registered_ranges(self):
    held = sample()
    empty = sim.sensor.Reading(crossing_station.Sample(crossing_body.Frame(crossing_rays.Evidence())), ())
    mixed = repeat.overlay(empty, held)
    self.assertTrue(mixed.valid)
    self.assertEqual((mixed.patches, mixed.original.corners), (held.patches, held.original.corners))
    self.assertEqual(sim.loss.remove(mixed), sim.Packet(empty.original, (), True))
    source = SimpleNamespace(capture=lambda i, x: held if i == 149 else empty, scene=SimpleNamespace(end=350))
    stale = repeat.Source(source, "stale")
    with self.assertRaises(ValueError):
      stale.capture(150, 15.)
    stale.capture(149, 15.)
    for i in (150, 200, 350):
      self.assertEqual(stale.capture(i, 16.), mixed)

  def test_flicker(self):
    source = SimpleNamespace(capture=lambda i, x: sample(), scene=SimpleNamespace(end=350))
    for pattern, valid in (("single", [False, True]*3), ("double", [False, True, True]*2)):
      src = repeat.Source(source, pattern)
      self.assertTrue(src.capture(149, 15.).valid)
      self.assertEqual([src.capture(i, 16.).valid for i in range(150, 156)], valid)

  def test_stopping_priority_and_forecast_bounds(self):
    choices = [(None, False, False), (None, True, False), (None, True, True), (18., False, False), (20., False, False)]
    for state, degraded, v, a in product(choices, (True, False), (0., .49, .5, 2., 10.), (-3., 0., .5)):
      item = sim.Item(*state, degraded)
      x = 19.1 if item.line == 20. else 16.
      previous, stop = sim.close.combined(item, x, v, a)
      self.assertEqual(sim.cautious(item, x, v, a), (min(previous, -1.) if degraded else previous, stop))
      if item.line == 20. and v > .5:
        self.assertLessEqual(sim.cautious(item, x, v, a)[0], -3.)
