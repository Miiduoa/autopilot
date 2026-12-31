import csv
import math
from itertools import product
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from openpilot.selfdrive.navigation import navd
from openpilot.tools.corolla_sil.junction import PLANTS, RADII, TURN, geometry
from openpilot.tools.corolla_sil.junction_distance import OFFSETS, estimates, historical, shifted
from openpilot.tools.corolla_sil.junction_nav import JunctionNav


class TestJunctionDistance(unittest.TestCase):
  def setUp(self):
    network = self.enterContext(patch("requests.sessions.Session.request", side_effect=AssertionError("No network")))
    self.addCleanup(network.assert_not_called)

  def test_perpendicular_error_moves_only_the_historical_radial_estimate(self):
    for side in RADII:
      with self.subTest(side=side), JunctionNav(side, TURN) as nav:
        nav.step(0., 0.)
        for i, north in enumerate((6., -6., 10., -10.), start=1):
          direction, reported, projection, radial = estimates(nav, float(i), 32., 0., north)
          self.assertEqual(direction, side)
          self.assertAlmostEqual(radial, TURN - math.hypot(32., north), delta=.001)
          self.assertAlmostEqual(projection, TURN - 32., delta=.001)
          self.assertLess(radial, projection - .5)
          self.assertAlmostEqual(reported, projection, delta=.00001)
          self.assertEqual(reported, nav.distance_m)

  def test_both_estimates_share_longitudinal_error(self):
    with JunctionNav("right", TURN) as nav:
      nav.step(0., 0.)
      for i, east in enumerate((-1., 0., 1.), start=1):
        direction, reported, projection, radial = estimates(nav, float(i), 30., east, 0.)
        self.assertEqual(direction, "right")
        self.assertAlmostEqual(radial, TURN - 30. - east, delta=.001)
        self.assertAlmostEqual(radial, projection, delta=.001)
        self.assertAlmostEqual(reported, projection, delta=.00001)

  def test_errors_can_cancel_only_in_the_radial_estimate(self):
    with JunctionNav("right", TURN) as nav:
      nav.step(0., 0.)
      for t, north in enumerate((6., -6.), start=1):
        _, reported, projection, radial = estimates(nav, float(t), 32., -.5, north)
        self.assertAlmostEqual(radial, TURN - 32., delta=.1)
        self.assertAlmostEqual(radial, TURN - math.hypot(31.5, north), delta=.001)
        self.assertAlmostEqual(projection, TURN - 32. + .5, delta=.001)
        self.assertAlmostEqual(reported, projection, delta=.00001)
        self.assertGreater(reported - radial, .5)

  def test_finite_segment_and_independent_message(self):
    with JunctionNav("left", TURN) as nav:
      nav.step(0., 0.)
      for t, x, remaining in ((1., -2., TURN), (2., TURN + 2., 0.)):
        _, reported, projection, _ = estimates(nav, t, x, 0., 0.)
        self.assertAlmostEqual(projection, remaining, delta=.00001)
        self.assertAlmostEqual(reported, projection, delta=.00001)

    original = navd.set_banner

    def changed(msg, banners, distance):
      original(msg, banners, distance)
      msg.maneuverDistance = 8.

    with JunctionNav("left", TURN) as nav, patch.object(navd, "set_banner", changed):
      nav.step(0., 0.)
      _, reported, projection, radial = estimates(nav, 1., 32., 0., 6.)
      self.assertEqual(reported, 8.)
      self.assertAlmostEqual(projection, TURN - 32., delta=.001)
      self.assertAlmostEqual(radial, TURN - math.hypot(32., 6.), delta=.001)

  def test_preserves_turn_direction_and_shape(self):
    for direction in ("left", "right"):
      s, k = geometry(direction)
      for offset in (-1., 0., 1.):
        station, curvature = shifted(direction, TURN + offset)
        self.assertEqual(station[0], 0.)
        np.testing.assert_allclose(np.subtract(station[1:], s[1:]), offset, atol=1e-10)
        self.assertEqual(curvature, k)
        self.assertAlmostEqual(np.trapezoid(curvature, station), np.trapezoid(k, s))


class TestDistanceEvidence(unittest.TestCase):
  def test_all_replayed_fixes_and_legacy_counterexamples(self):
    def read(name):
      path = Path(__file__).resolve().parents[3] / f"docs/altis/research/junction_distance{name}.csv"
      with path.open(newline="") as f:
        return list(csv.DictReader(f))

    current, previous = read("_current"), read("")
    expected = set(product(("green", "red"), RADII, PLANTS, OFFSETS))
    self.assertEqual(len(current), 72)
    for row, old in zip(current, previous, strict=True):
      dx, dy = float(row["east_error_m"]), float(row["north_error_m"])
      expected.remove((row["case"], row["intended"], row["plant"], (dx, dy)))
      travel = float(row["travel_m"])
      # Resolve the 44 m eastbound fixture directly, without navigation helpers.
      along = min(44., max(0., travel + dx))
      self.assertAlmostEqual(float(row["radial_m"]), 44. - math.hypot(travel + dx, dy), delta=.0002)
      for key in ("reported_m", "projected_m"):
        self.assertAlmostEqual(float(row[key]), 44. - along, delta=.0002)
      self.assertAlmostEqual(float(row["nav_error_m"]), -dx, delta=.0001)
      for suffix in ("margin_m", "delayed_m"):
        self.assertAlmostEqual(float(row["nav_" + suffix]), float(row["projection_" + suffix]), delta=.00011)
      # Preserve every legacy distance, time and path score, including the mixed-error reversal.
      self.assertEqual(historical(row), old)
      if (dx, dy) in ((0., 10.), (-.5, 6.)):
        self.assertEqual(float(row["radial_margin_m"]) < 0., dy == 10.)
        self.assertEqual(float(row["nav_margin_m"]) < 0., dy == 6.)
    self.assertFalse(expected)
    for prefix, nominal, late in (("radial", 32, 41), ("nav", 32, 56), ("projection", 32, 56)):
      self.assertEqual(sum(float(r[prefix + "_margin_m"]) < 0. for r in current), nominal)
      self.assertEqual(sum(float(r[prefix + "_delayed_m"]) < 0. for r in current), late)
