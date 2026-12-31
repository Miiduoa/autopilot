import unittest

import numpy as np

from openpilot.tools.corolla_sil.junction import LINE, at_station
from openpilot.tools.corolla_sil.junction_conflicts import ACTORS, CENTERS, RED_END, encounter, interval
from openpilot.tools.corolla_sil.sim import CAR_LENGTH

PERSON, CAR = ACTORS


class TestConflictIntervals(unittest.TestCase):
  def test_independent_dimensions(self):
    self.assertAlmostEqual(PERSON.bounds[0], 37.2)
    self.assertAlmostEqual(PERSON.bounds[1], 42.43)
    self.assertAlmostEqual(PERSON.half_time, 1.)
    self.assertAlmostEqual(CAR.bounds[0], 36.5)
    self.assertAlmostEqual(CAR.bounds[1], 42.93)
    self.assertAlmostEqual(CAR.half_time, .3858)
    self.assertEqual(len(CENTERS), 28)
    self.assertLess(CENTERS[-1] + PERSON.half_time, RED_END)

  def test_first_and_last_edge_plateaus(self):
    t = np.arange(8.)
    for actor in ACTORS:
      a, b = actor.bounds
      self.assertEqual(interval(t, np.array([0., a, a, a, b, b, b, b + 1.]), actor), (1., 6.))
      self.assertEqual(interval(t, np.full_like(t, b), actor), (0., 7.))
      self.assertIsNone(interval(t, np.full_like(t, b + 1e-5), actor))
      self.assertIsNone(interval(t, np.full_like(t, a - 1e-5), actor))

  def test_touching_corner_and_near_miss(self):
    # Last actor leaves at 9.75 s. Reach the near edge at precisely this instant.
    t = np.array([0., 10.])
    for dt, expected in ((0., 1), (1e-6, 0), (-1e-6, 1)):
      speed = PERSON.bounds[0] / (9.75 + dt)
      row = encounter(t, speed * t, np.full_like(t, speed), PERSON)
      self.assertEqual(row["contacts"], expected)
      if expected:
        self.assertEqual(row["first_center_s"], CENTERS[-1])
        self.assertAlmostEqual(row["min_ego_kph"], 3.6 * speed)
      else:
        self.assertIsNone(row["earliest_contact_s"])

  def test_side_contact_with_stationary_ego(self):
    t = np.array([0., 10.])
    for actor in ACTORS:
      # The front has passed and the side is still in the crossing.
      row = encounter(t, np.full_like(t, actor.station + CAR_LENGTH / 2.), np.zeros_like(t), actor)
      self.assertEqual(row["contacts"], len(CENTERS))
      self.assertEqual(row["stationary_contacts"], len(CENTERS))
      self.assertEqual(row["min_ego_kph"], 0.)
      self.assertAlmostEqual(row["earliest_contact_s"], CENTERS[0] - actor.half_time)

  def test_contact_between_samples(self):
    t = np.array([0., 4., 6., 10.])
    x = t * 8.
    for actor in ACTORS:
      # Neither the 4 s nor the 6 s sample intersects.
      self.assertLess(x[1], actor.bounds[0])
      self.assertGreater(x[2], actor.bounds[1])
      row = encounter(t, x, np.full_like(t, 8.), actor)
      self.assertGreater(row["contacts"], 0)
      self.assertAlmostEqual(row["earliest_contact_s"], actor.bounds[0] / 8.)
      self.assertAlmostEqual(row["max_ego_kph"], 28.8)
      self.assertEqual(row["contacts"], 1 + 4 * (row["last_center_s"] - row["first_center_s"]))

  def test_incomplete_horizon(self):
    t = np.arange(10.)
    with self.assertRaises(ValueError):
      encounter(t, t, np.ones_like(t), PERSON)

  def test_final_red_interval(self):
    t = np.array([0., 9.99, 10.])
    v = np.ones_like(t)
    hit, speed = at_station(t, np.array([0., LINE - .005, LINE + .005]), v, LINE)
    assert hit is not None and speed is not None
    self.assertAlmostEqual(hit, 9.995)
    self.assertAlmostEqual(speed, 3.6)
    at_green, _ = at_station(t, np.array([0., LINE - .01, LINE]), v, LINE)
    self.assertEqual(at_green, RED_END)
