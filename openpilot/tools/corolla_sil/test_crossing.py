"""Geometry, observation boundaries, and closed-loop controls for the crossing experiment."""
import unittest
from dataclasses import replace

import numpy as np

from openpilot.tools.corolla_sil.crossing import EDGE, Crossing, Track, cases, contact_time, evaluate


class TestContact(unittest.TestCase):
  def setUp(self):
    self.t = np.array([-1., 0., 1., 2., 3., 4.])
    self.front = self.t * 10.
    self.case = Crossing("cross", 36, 20., y0=-EDGE - 2., vy=1.)

  def hit(self, **changes):
    case = replace(self.case, **changes)
    return contact_time(case, self.t, self.front, case.gap)

  def test_side_after_front_passed(self):
    self.assertAlmostEqual(self.hit(gap=17.), 2.)
    self.assertAlmostEqual(self.hit(gap=17., y0=EDGE + 2., vy=-1.), 2.)
    self.assertIsNone(self.hit(gap=15.))  # rear has also passed

  def test_stop_before_and_on_edge(self):
    self.assertIsNone(self.hit(walk_for=1.99))
    self.assertAlmostEqual(self.hit(walk_for=2.), 2.)
    self.assertIsNone(self.hit(vy=0.))
    self.assertAlmostEqual(self.hit(y0=0., vy=0.), 1.97)

  def test_front_contact_and_clearance_between_ticks(self):
    self.assertAlmostEqual(self.hit(y0=-1.), 1.97)
    self.assertIsNone(self.hit(y0=0.))
    self.assertIsNone(self.hit(gap=41.))
    self.assertIsNone(self.hit(y0=-10., vy=1.))

  def test_contact_when_car_has_already_stopped(self):
    x = np.minimum(self.front, 18.)
    self.assertIsNone(contact_time(self.case, self.t, x, 20.))
    self.assertEqual(contact_time(self.case, self.t, x, 18.), 2.)


class TestTrack(unittest.TestCase):
  def test_predict_toward_but_not_away(self):
    for sign in (-1, 1):
      for speed, expected in ((1., True), (-1., False), (0., False)):
        track = Track()
        self.assertIsNone(track.lead(0., (34., sign * 3.), "projected"))
        self.assertEqual(track.lead(.1, (34., sign * (3. - .1 * speed)), "projected") is not None, expected)

  def test_dropout_and_reacquisition(self):
    track = Track()
    self.assertIsNone(track.lead(0., None, "projected"))
    self.assertEqual(track.lead(.1, (12., 0.), "projected"), (12., 0.))
    self.assertIsNone(track.lead(.2, None, "in_path"))
    self.assertEqual(track.lead(.2, None, "projected"), (12., 0.))
    self.assertIsNone(track.lead(.8, None, "projected"))
    self.assertIsNone(track.lead(1., (12., -3.), "projected"))
    self.assertEqual(track.vy, 0.)

  def test_retention_requires_a_conflict_and_expires(self):
    track = Track()
    self.assertIsNone(track.lead(0., (20., -3.), "retained"))
    self.assertIsNone(track.lead(1., None, "retained"))
    self.assertEqual(track.lead(2., (20., 0.), "retained"), (20., 0.))
    self.assertEqual(track.lead(5., None, "retained"), (20., 0.))
    self.assertIsNone(track.lead(5.05, None, "retained"))
    self.assertIsNone(track.lead(5.1, (20., -3.), "retained"))
    self.assertIsNone(track.lead(5.2, None, "retained"))

  def test_missing_and_delayed_input(self):
    case = Crossing("test", 30, 25., dropout=(1., 2.))
    for t, ok in ((0., False), (.3, True), (1., False), (2., True)):
      self.assertEqual(case.visible(t), ok)
      self.assertFalse(replace(case, missed=True).visible(t))


class TestCrossingLoop(unittest.TestCase):
  def test_pause_in_path(self):
    case = next(c for c in cases() if c.name == "pause")
    current = evaluate(case, "nominal", "in_path")
    projected = evaluate(case, "nominal", "projected")
    assert projected.first_lead_s is not None and current.first_lead_s is not None
    self.assertLess(projected.first_lead_s, current.first_lead_s)
    self.assertIsNone(projected.contact_s)
    assert projected.end_kph is not None
    self.assertLess(projected.end_kph, 0.1)

  def test_unobserved_pedestrian_still_scored(self):
    case = next(c for c in cases() if c.name == "miss")
    result = evaluate(case, "nominal", "projected")
    self.assertIsNone(result.first_lead_s)
    self.assertIsNotNone(result.contact_s)
    assert result.impact_kph is not None
    self.assertGreater(result.impact_kph, 25.)
    self.assertIsNone(result.end_kph)

  def test_stationary_outside_path(self):
    case = next(c for c in cases() if c.name == "wait_at_curb")
    result = evaluate(case, "nominal", "projected")
    self.assertIsNone(result.contact_s)
    self.assertIsNone(result.first_lead_s)
    self.assertLess(result.peak_decel, .5)
