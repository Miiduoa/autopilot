"""Synthetic sight only. Check finite sampling, missing evidence and causality at release."""
from dataclasses import replace
import unittest

import numpy as np

from openpilot.tools.corolla_sil import crossing_body as b, crossing_body_scene as scenes, crossing_body_sil as sil
from openpilot.tools.corolla_sil import crossing_rays as rays, crossing_side as side


class TestSight(unittest.TestCase):
  def test_contiguous_symmetric_band(self):
    self.assertEqual(b.span([]), 0.)
    self.assertEqual(b.span([-.31, .31]), 0.)
    self.assertAlmostEqual(b.span([.2, -.2, -.6, .9, -.95, 2.]), .5)
    self.assertAlmostEqual(b.span([.2, .6, .8, -.2, -.6, -.95]), 1.1)
    self.assertAlmostEqual(b.span([.25]), .05)
    self.assertAlmostEqual(b.span([-.1, .1, .7, -.7]), .4)
    for invalid in ([.1, np.nan], [[.1]]):
      with self.assertRaises(ValueError):
        b.span(invalid)

  def test_range_matches_prior_at_both_corners(self):
    for front in (rays.DEPTH-9., rays.DEPTH-3., rays.DEPTH, rays.DEPTH+.3):
      for boxes in (rays.world("van").frames[100], rays.world("stay").frames[0], ()):
        for sign in (-1, 1):
          d = b.beams(boxes, front, sign)
          ok = d <= 8.
          raw = np.column_stack((sign*(.90+side.DX[ok]*d[ok]), front+side.DZ[ok]*d[ok]))
          np.testing.assert_allclose(raw, side.returns(boxes, front, sign), rtol=0., atol=1e-11)
    with self.assertRaises(ValueError):
      b.beams((), rays.DEPTH, 0)
    for data in (np.zeros(2), np.full(270, -1.), np.full(270, np.nan)):
      with self.assertRaises(ValueError):
        b.view(15., 1, data, 8.)

  def test_static_boxes_never_certified_free(self):
    cam = rays.Camera()
    for x in np.arange(-12., 12.01, .15):
      obj = (rays.Box(x-.30, x+.30, b.MID-.30, b.MID+.30, 1.70),)
      for travel in (12., 15.15, 15.30, 17.8):
        f = b.observe(cam, obj, obj, travel)
        self.assertLessEqual(f.short, f.long+1e-8)
        for width in (f.image, f.low, f.short, f.long):
          self.assertLessEqual(width, abs(x)+1e-8)
    f = b.observe(cam, (), (), 15.29745)
    self.assertTrue(3.2 < f.image < 3.3)
    self.assertEqual(f.low, 0.)
    self.assertTrue(8.25 < f.short < 8.7 < 10.2 < f.long)
    missing = b.observe(cam, None, None, 15.29745)
    self.assertEqual(missing, b.Frame(rays.Evidence()))

  def test_foreground_occlusion_removes_support(self):
    wall = (rays.Box(-5., -1.5, b.MID-1.5, b.MID-.7, 2.),)
    view = b.observe(rays.Camera(), wall, wall, 15.)
    self.assertLess(view.long, 4.)
    self.assertEqual(view.buffer, 0)

  def test_unsupported_height_is_not_an_empty_scene(self):
    low = (rays.Box(-.3, .3, b.MID-.3, b.MID+.3, .2),)
    f = b.observe(rays.Camera(), low, low, 15.29745)
    self.assertGreater(f.long, 10.2)
    high = (replace(low[0], height=.3),)
    self.assertAlmostEqual(b.observe(rays.Camera(), high, high, 15.29745).long, 0.)

  def test_gate_never_clears_at_equality_or_on_dropout(self):
    for rule, (field, horizon) in b.CHECKS.items():
      limit = b.required(rule, 5)
      self.assertAlmostEqual(limit, 1.2+1.5*(.5+horizon))
      gate = b.Gate(rule, 5)
      clear = b.Frame(rays.Evidence(wide=12))
      self.assertTrue(gate.step(b.Frame(rays.Evidence(count=3))))
      for _ in range(20):
        self.assertTrue(gate.step(clear))
      self.assertTrue(gate.step(replace(clear, **{field: limit})))
      self.assertFalse(gate.step(replace(clear, **{field: limit+.01})))
      self.assertFalse(gate.step(clear))
      self.assertTrue(gate.step(b.Frame(rays.Evidence(nearby=3))))
      for _ in range(20):
        self.assertTrue(gate.step(clear))
    with self.assertRaises(ValueError):
      b.required("tail", 0)

  def test_no_early_information_at_turn(self):
    for end in scenes.ENDS:
      n = 50+end//15
      stay = scenes.path(end, 0)
      for speed in scenes.SPEEDS[1:]:
        turn = scenes.path(end, speed)
        np.testing.assert_array_equal(turn[:n+1], stay[:n+1])
        self.assertAlmostEqual(turn[n]-turn[n+1], speed*.01)
        self.assertAlmostEqual(turn[-1], max(0., end*.01-(20.-n/10.)*(speed/10.)))
        self.assertLess(turn[-1], b.TOUCH)
    a = scenes.Sensor("x1050_25")
    c = scenes.Sensor("x1050_0")
    for i in (0, 55, 118, 119, 120):
      self.assertEqual(a.capture(i, 15.29745), c.capture(i, 15.29745))

  def test_batch_and_streaming(self):
    for delay in (2, 5):
      sensor = scenes.Sensor("x1050_25")
      for rule in b.RULES:
        live = sil.Live(sensor, rule, delay)
        for tick in range(2*b.N-1):
          received = live.at(tick, min(15.29745, .06*tick))
          self.assertEqual(received, (18.,) if live.flags[-1] else ())
        np.testing.assert_array_equal(live.flags, sil.audit(live.frames, rule, delay))
        self.assertEqual(len(live.frames), b.N)
    with self.assertRaises(ValueError):
      sil.Live(sensor, "watch", 2).at(1, 0.)
