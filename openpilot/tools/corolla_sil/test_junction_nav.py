import unittest
from unittest.mock import patch

from openpilot.selfdrive.navigation import navd
from openpilot.tools.corolla_sil.junction_nav import JunctionNav


class TestJunctionNav(unittest.TestCase):
  def setUp(self):
    self.request = self.enterContext(patch('requests.sessions.Session.request', side_effect=AssertionError("unexpected network access")))
    self.addCleanup(self.request.assert_not_called)

  def test_approach_both_directions(self):
    for direction in ('left', 'right'):
      with self.subTest(direction=direction), JunctionNav(direction, 110.) as nav:
        self.assertIsNone(nav.distance_m)
        for t in range(11):
          self.assertEqual(nav.step(t, 10. * t), direction)
          assert nav.distance_m is not None
          self.assertAlmostEqual(nav.distance_m, 110. - 10. * t, delta=0.01)
        nav.http.get.assert_called_once()

  def test_stale_at_start_loss_and_recovery(self):
    with JunctionNav('left', 50.) as nav:
      self.assertIsNone(nav.step(0., 0., outage=True))
      self.assertIsNone(nav.distance_m)
      nav.http.get.assert_not_called()
      self.assertEqual(nav.step(1., 8.), 'left')
      for t in (2., 3.):
        self.assertIsNone(nav.step(t, 8. * t, outage=True))
        self.assertIsNone(nav.distance_m)
      self.assertEqual(nav.step(4., 32.), 'left')
      assert nav.distance_m is not None
      self.assertAlmostEqual(nav.distance_m, 18., delta=0.01)
      nav.http.get.assert_called_once()

  def test_uses_published_instruction(self):
    def change_banner(instruction, banners, distance):
      instruction.maneuverType = 'turn'
      instruction.maneuverModifier = 'right'
      instruction.maneuverDistance = 12.

    with JunctionNav('left', 50.) as nav, patch.object(navd, 'set_banner', change_banner):
      self.assertEqual(nav.step(0., 0.), 'right')
      self.assertEqual(nav.distance_m, 12.)
    with self.assertRaises(RuntimeError):
      nav.step(1., 10.)

  def test_invalid_route(self):
    for direction, distance in [('ahead', 10.), ('left', 0.), ('right', float('nan'))]:
      with self.subTest(direction=direction, distance=distance), self.assertRaises(ValueError):
        JunctionNav(direction, distance)
