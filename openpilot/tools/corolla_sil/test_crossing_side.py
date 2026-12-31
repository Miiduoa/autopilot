"""Offline tests of the additional veto and its transport. No actual sensor is assumed."""
from types import SimpleNamespace
import unittest

import numpy as np

from openpilot.tools.corolla_sil import crossing_rays as rays, crossing_side as side, crossing_side_score as score, crossing_side_sil as sil


def person(x, z=rays.DEPTH, h=1.7):
  return rays.Box(x-.3, x+.3, z, z+.6, h)


class TestCornerScan(unittest.TestCase):
  def test_boundaries_and_reflection(self):
    for x in (0., 1.5, 2.4, 3.6):
      p = side.probe((person(x),), 15.)
      self.assertEqual(p, side.probe((person(-x),), 15.))
      self.assertEqual(p[0] >= 3, x <= 1.5)
      self.assertEqual(p[1] >= 3, x <= 2.4)
    for obj in ((), (person(0., h=.299),), (person(0., z=rays.DEPTH+1.),)):
      self.assertEqual(side.probe(obj, 15.), (0, 0))
    self.assertEqual(side.probe((person(0.),), 9.), (0, 0))
    self.assertGreater(side.probe((person(0., h=.3),), 15.)[0], 2)

  def test_nearest_surface_wins(self):
    wall = rays.Box(-2., 2., rays.DEPTH-2., rays.DEPTH-1., .4)
    self.assertEqual(side.probe((wall, person(0.)), 14.), (0, 0))
    self.assertEqual(side.probe((person(0.), wall), 14.), (0, 0))
    for sign in (-1, 1):
      self.assertEqual(len(side.returns((person(0.),), rays.DEPTH+1., sign)), 0)
      hits = side.returns((person(sign*1.5),), rays.DEPTH+1., sign)
      self.assertGreaterEqual(len(hits), 3)
      self.assertTrue((hits[:, 0]*sign >= 1.2-1e-10).all())

  def test_faults_only_affect_the_intended_channel(self):
    for name in ("stale", "missing"):
      f = side.Sensor(name).capture(60, 15.)
      self.assertGreaterEqual(f.scan, 3)
      self.assertFalse(f.camera.warning)
    fake = side.Sensor("false").capture(25, 10.)
    self.assertTrue(fake.camera.warning)
    self.assertEqual((fake.scan, fake.buffer), (0, 0))
    self.assertEqual(len(side.scene("false").scene.gt), 0)

  def test_no_future_inputs(self):
    for name, tick, match in (("turn92", 92, "linger"), ("far94", 94, "distant")):
      a, b = side.Sensor(name), side.Sensor(match)
      for i in range(tick+1):
        self.assertEqual(a.capture(i, 15.), b.capture(i, 15.))
      self.assertGreaterEqual(a.capture(tick+12, 15.).scan, 3)
      self.assertEqual(b.capture(tick+12, 15.).scan, 0)

  def test_composition_exact_hold_and_delivery(self):
    signal = side.Sample(rays.Evidence(count=3))
    clear = side.Sample(rays.Evidence(wide=12))
    frames = [signal]+[clear]*(rays.N-1)
    frames[36] = side.Sample(clear.camera, 2, 3)
    frames[39] = side.Sample(clear.camera, 3, 3)
    for rule in side.RULES:
      live = sil.Live(SimpleNamespace(capture=lambda i, x: frames[i]), rule, 5)
      for i in range(301):
        command = live.at(i, 0.)
        self.assertEqual(command, (rays.LINE,) if live.commands[-1] else ())
      np.testing.assert_array_equal(live.commands, sil.audit(rule, 5, frames))
      end = 28 if rule in ("both", "wait") else 18
      selected = [*range(5, end)]
      if rule == "buffer":
        selected.append(41)
      if rule in ("both", "scan", "buffer"):
        selected.append(44)
      self.assertEqual(np.flatnonzero(live.commands).tolist(), selected)

  def test_clock_and_invalid_geometry(self):
    with self.assertRaises(ValueError):
      side.returns((), 0., 0)
    with self.assertRaises(ValueError):
      side.Sensor("unknown")
    with self.assertRaises(ValueError):
      side.Advisory("unknown")
    for delay in (True, 0, -2, 151, 2.5):
      with self.assertRaises(ValueError):
        sil.Live(side.Sensor("exit"), "scan", delay)
    live = sil.Live(side.Sensor("exit"), "scan", 5)
    with self.assertRaises(ValueError):
      live.at(1, 0.)
    with self.assertRaises(ValueError):
      live.capture(0, float("nan"))

  def test_exposure_ends_at_first_contact(self):
    result = SimpleNamespace(t=np.arange(1501)/100., cols={"x": np.arange(1501)*.02})
    frames = [side.Sample(rays.Evidence())]*rays.N
    frames[89] = side.Sample(rays.Evidence(), 3, 3)
    for end, front, receipt in ((8.9, None, None), (9., 9., None), (9.1, 9., 9.1)):
      x = score.exposure(result, frames, 2, {"release_s": 7., "contact_s": end, "advanced_m": 2*end})
      self.assertEqual(x["front_s"], front)
      self.assertEqual(x["scan_s"], receipt)
      self.assertIsNone(x["tail_s"])
    self.assertAlmostEqual(score.cross(result.t, result.cols["x"], 23.23, 15.), 11.615)
