"""Functional boundaries for delayed anonymous positions in desktop-only SIL."""
from dataclasses import replace
import unittest

import numpy as np

from openpilot.tools.corolla_sil import crossing_body as b, crossing_rays as rays, crossing_station as s
from openpilot.tools.corolla_sil import crossing_station_sil as sim


class TestStations(unittest.TestCase):
  def test_vote(self):
    self.assertIsNone(s.estimate([]))
    self.assertIsNone(s.estimate([18.69]*12+[19.00, 19.01, 19.10]))
    self.assertEqual(s.estimate([22.4]*8+[19.7-1e-12, 19.71, 19.79]), 19.7)
    for value in ([np.inf], [np.nan], [[19.]]):
      with self.assertRaises(ValueError):
        s.estimate(value)

  def test_parallax_and_crop(self):
    obj = (rays.Box(-.3, .3, 24.9, 25.5, 1.7),)
    camera = rays.Camera()
    for x in (5., 15., 18.578, 22.):
      z, n = s.stereo(camera, obj, x, 0.)
      self.assertEqual(n, camera.observe(obj, x).count)
      self.assertEqual(z, 23.4)
    self.assertEqual(s.stereo(camera, obj, 22.9, 0.), (None, 0))
    self.assertEqual(s.planar(obj, 22.9, 0.), 23.4)
    self.assertIsNone(s.planar(obj, 10., 0.))
    for blank in (None, (), (replace(obj[0], height=.2),)):
      self.assertEqual(s.stereo(camera, blank, 17., 0.), (None, 0))
      self.assertIsNone(s.planar(blank, 17., 0.))

  def test_nearer_surface_blocks_background(self):
    wide = rays.Box(-1.8, 1.8, 21.50, 22.10, 1.7)
    hidden = rays.Box(-.3, .3, 25.00, 25.60, 1.7)
    for image in ((wide,), (wide, hidden), (hidden, wide)):
      self.assertEqual(s.stereo(rays.Camera(), image, 16., 0.)[0], 20.)
      self.assertEqual(s.planar(image, 16., 0.), 20.)
    curb = (replace(hidden, left=-2.4, right=-1.8),)
    self.assertIsNone(s.stereo(rays.Camera(), curb, 16., 0.)[0])
    self.assertEqual(s.planar(curb, 16., 0.), 23.5)

  def test_no_cancellation(self):
    original = b.Frame(rays.Evidence(count=3))
    both = s.Sample(original, 21., 20.)
    for mode, other in zip(s.MODES, ((), (21.,), (21.,), (20., 21.), (20., 21.)), strict=True):
      source = s.Positions(mode, 5)
      self.assertEqual(source.step(both), (18., *other))
      retained = other if mode in ("memory", "retain") else ()
      self.assertEqual(source.step(sim.EMPTY), (18., *retained))
      # Repeating empty deliveries cannot establish release of the original veto.
      for _ in range(110):
        self.assertEqual(source.step(sim.EMPTY), (18., *retained))

  def test_earliest_receipt_only(self):
    class Pulses:
      def capture(self, i, travel):
        return s.Sample(sim.EMPTY.original, 23.4) if i == 2 else sim.EMPTY

    for delay in (2, 5):
      for mode in s.MODES:
        live = sim.Live(Pulses(), mode, delay)
        times = [i for i in range(21) if live.at(i, 16.)]
        at = 2*(delay+2)
        expected = [] if mode == "fixed" else list(range(at, 21)) if mode in ("retain", "memory") else [at, at+1]
        self.assertEqual(times, expected)
        with self.assertRaises(ValueError):
          live.at(25, 16.)

  def test_second_half_tick_at_old_line(self):
    # Force the vehicle to cross between two exposure times.
    class Pair:
      def capture(self, i, travel):
        return s.Sample(b.Frame(rays.Evidence(count=3)), 20.4)

    live = sim.Live(Pair(), "optical", 2)
    path = [17.5, 17.6, 17.7, 17.8, 17.9, 18.]
    chosen = [next((z for z in live.at(i, x) if z > x), None) for i, x in enumerate(path)]
    self.assertEqual(chosen, [None]*4+[18., 20.4])

  def test_faults_do_not_relabel_pedestrians(self):
    cache = {}
    ref = sim.Sensor("z540_115", cache).scene.gt
    for name in sim.STRESS:
      np.testing.assert_array_equal(sim.Sensor(name, cache).scene.gt, ref)
    for name in ("flash", "echo"):
      sensor = sim.Sensor(name, cache)
      np.testing.assert_array_equal(sensor.scene.gt, sim.Sensor("z540_0", cache).scene.gt)
      self.assertEqual(sensor.capture(145, 16.).optical, 23.4)
      self.assertIsNone(sensor.capture(152, 16.).optical)
    self.assertIsNone(sim.Sensor("low", cache).capture(155, 16.).corners)
    self.assertEqual(sim.Sensor("plus", cache).capture(155, 16.).corners, 24.4)

  def test_repeated_range_only(self):
    from openpilot.tools.corolla_sil.crossing_station_twins import Confirmed

    elevated = s.Sample(sim.EMPTY.original, 23.4, 23.4)
    shifted = s.Sample(sim.EMPTY.original, None, 23.5)
    policy = Confirmed(2)
    seq = [elevated, sim.EMPTY, elevated, shifted, elevated, elevated, shifted, sim.EMPTY]
    self.assertEqual([policy.step(q) for q in seq],
                     [(23.4,), (), (23.4,), (23.5,), (23.4,), (23.4,), (23.4, 23.5), (23.4,)])

  def test_unobservable_twins(self):
    from openpilot.tools.corolla_sil.crossing_station_twins import twin

    for name in ("flash", "echo"):
      sensor, hidden = twin(name)
      physical = hidden.gt[hidden.gt[:, 1] == 2, 6]
      reported = sensor.scene.gt[sensor.scene.gt[:, 1] == 2, 6]
      self.assertTrue(np.all(physical[145:] == 0.))
      self.assertTrue(np.all(reported == -4.8))
      self.assertFalse(np.array_equal(physical, reported))
      self.assertEqual(sensor.capture(145, 16.).optical, 23.4)
      self.assertIsNone(sensor.capture(153, 16.).optical)

  def test_reject_invalid_policy_input(self):
    for term in (np.inf, np.nan, 18.6, 18.):
      with self.assertRaises(ValueError):
        s.Positions("spread", 2).step(s.Sample(sim.EMPTY.original, term))
    with self.assertRaises(ValueError):
      s.Positions("unknown", 2)
    with self.assertRaises(ValueError):
      s.Positions("fixed", True)
    with self.assertRaises(ValueError):
      sim.Sensor("unlisted", {})


if __name__ == "__main__":
  unittest.main()
