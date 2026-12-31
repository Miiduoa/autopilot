"""Offline replays through navd. Route instructions are display data and do not actuate the car."""
import os
import unittest
from math import cos, radians
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from openpilot.selfdrive.navigation import helpers
from openpilot.selfdrive.navigation.navd import RouteEngine
from openpilot.selfdrive.navigation.route import METERS_PER_DEGREE


def point(east: float, south: float = 0.) -> tuple[float, float]:
  """Synthetic intersection at latitude 25 degrees. Distances are in meters."""
  return 121.5 + east / (METERS_PER_DEGREE * cos(radians(25.))), 25. - south / METERS_PER_DEGREE


class TestNavigationReplay(unittest.TestCase):
  def setUp(self):
    self.enterContext(patch.dict(os.environ, MAPBOX_TOKEN='offline'))
    self.enterContext(patch('openpilot.selfdrive.navigation.navd.cloudlog'))
    self.clock = self.enterContext(patch.object(helpers, 'time'))
    self.get = self.enterContext(patch('requests.get'))
    self.get.return_value.status_code = 200
    self.get.return_value.json.return_value = {'routes': [{'legs': [{'steps': [
      {'geometry': {'coordinates': [point(0), point(110), point(120)]}, 'distance': 120., 'duration': 12.,
       'bannerInstructions': [{'distanceAlongGeometry': 75., 'primary': {'text': '右轉', 'type': 'turn', 'modifier': 'right'}}]},
      {'geometry': {'coordinates': [point(120), point(120, 100)]}, 'distance': 100., 'duration': 10.,
       'bannerInstructions': [{'distanceAlongGeometry': 75., 'primary': {'text': '抵達目的地', 'type': 'arrive'}}]},
    ]}]}]}
    self.sm = MagicMock(frame=0)
    self.sm.valid = {'gpsLocation': False, 'gpsLocationExternal': True}
    self.pm = MagicMock()
    lon, lat = point(120, 100)
    self.params = {'NavDestination': {'longitude': lon, 'latitude': lat}}
    self.engine = RouteEngine(self.sm, self.pm, params=self.params)

  def step(self, east, south=0., age=0.):
    self.sm.frame += 1
    now = 100. + self.sm.frame
    self.clock.monotonic.return_value = now
    self.sm.recv_time = {'gpsLocationExternal': now - age}
    self.sm.logMonoTime = {'gpsLocationExternal': int((now - age) * 1e9)}
    lon, lat = point(east, south)
    self.sm.__getitem__.return_value = SimpleNamespace(hasFix=True, longitude=lon, latitude=lat, bearingDeg=180 if south else 90)
    self.pm.reset_mock()
    self.engine.update()
    # Require a new packet each time. RouteEngine.update catches internal errors.
    instruction, = [call.args[1] for call in self.pm.send.call_args_list if call.args[0] == 'navInstruction']
    return instruction

  def test_right_turn_then_arrival(self):
    for east in range(0, 121, 10):
      msg = self.step(east)
      self.assertTrue(msg.valid)
      self.assertEqual(msg.navInstruction.maneuverModifier, 'right')
      self.assertAlmostEqual(msg.navInstruction.maneuverDistance, 120. - east, delta=0.1)
      self.assertEqual(msg.navInstruction.showFull, east > 45)
    for south in range(10, 101, 10):
      msg = self.step(120, south)
      if south >= 30:  # allow for navd's transition threshold and one tick to publish the next step
        self.assertEqual(msg.navInstruction.maneuverType, 'arrive')
        self.assertAlmostEqual(msg.navInstruction.distanceRemaining, 100. - south, delta=0.1)
    self.get.assert_called_once()

  def test_gps_outage_recovery_and_cancel(self):
    before = self.step(70)
    self.assertAlmostEqual(before.navInstruction.maneuverDistance, 50., delta=0.1)
    route = self.engine.route
    self.sm.frame += 1  # GPS messages stopped arriving
    for age in (2., 3., 4.):
      msg = self.step(70, age=age)
      self.assertIsNone(helpers.latest_gps_source(self.sm))
      self.assertFalse(msg.valid)
      self.assertEqual(msg.navInstruction.maneuverType, '')
      self.assertIs(self.engine.route, route)
    recovered = self.step(100)
    self.assertTrue(recovered.valid)
    self.assertAlmostEqual(recovered.navInstruction.maneuverDistance, 20., delta=0.1)
    self.params.pop('NavDestination')
    self.assertFalse(self.step(110, age=2.).valid)
    self.assertIsNone(self.engine.route)
    self.get.assert_called_once()

  def test_fix_expires_during_route_request(self):
    def delayed_response(*args, **kwargs):
      self.clock.monotonic.return_value += 3.
      return self.get.return_value

    self.get.side_effect = delayed_response
    self.assertFalse(self.step(0).valid)
    self.assertIsNotNone(self.engine.route)
    self.sm.frame += 3
    self.assertTrue(self.step(40).valid)
    self.get.assert_called_once()

  def test_change_destination_during_outage(self):
    self.assertTrue(self.step(0).valid)
    self.assertGreater(self.engine.recompute_hold, 0)
    lon, lat = point(120, -100)
    self.params['NavDestination'] = {'longitude': lon, 'latitude': lat}
    self.assertFalse(self.step(10, age=3.).valid)
    self.assertIsNone(self.engine.route)
    self.assertFalse(self.step(20, age=4.).valid)
    self.get.assert_called_once()
    replacement = self.get.return_value.json.return_value['routes'][0]['legs'][0]['steps']
    replacement[0]['bannerInstructions'][0]['primary'] = {'text': '左轉', 'type': 'turn', 'modifier': 'left'}
    replacement[1]['geometry']['coordinates'] = [point(120), point(120, -100)]
    msg = self.step(30)
    self.assertTrue(msg.valid)
    self.assertEqual(msg.navInstruction.maneuverModifier, 'left')
    self.assertEqual(self.get.call_count, 2)
    self.assertEqual(self.engine.nav_destination, (lon, lat))

  def test_cancel_while_request_in_flight(self):
    def cancel(*args, **kwargs):
      self.params.pop('NavDestination')
      return self.get.return_value

    self.get.side_effect = cancel
    self.assertFalse(self.step(0).valid)
    self.assertIsNone(self.engine.route)
    self.get.assert_called_once()

  def test_no_route_from_old_fix(self):
    self.params.pop('NavDestination')
    self.assertFalse(self.step(0).valid)
    lon, lat = point(120, 100)
    self.params['NavDestination'] = {'longitude': lon, 'latitude': lat}
    self.assertFalse(self.step(10, age=3.).valid)
    self.get.assert_not_called()
    self.assertTrue(self.step(20).valid)
    self.get.assert_called_once()

  def test_invalid_position_and_recovery(self):
    self.assertTrue(self.step(0).valid)
    for east, south in ((float("nan"), 0.), (0., float("inf")), (10_000_000., 0.), (0., 15_000_000.)):
      with self.subTest(east=east, south=south):
        self.assertFalse(self.step(east, south).valid)
    self.assertEqual(self.engine.last_position, point(0))
    self.assertTrue(self.step(10).valid)
    self.get.assert_called_once()

  def test_invalid_destination_clears_previous_guidance(self):
    for bad in ({}, {"longitude": 0., "latitude": 95.}, {"longitude": True, "latitude": 1.}, {"longitude": float("nan"), "latitude": 0.}):
      with self.subTest(bad=bad):
        lon, lat = point(120, 100)
        self.params["NavDestination"] = {"longitude": lon, "latitude": lat}
        self.assertTrue(self.step(0).valid)
        self.params["NavDestination"] = bad
        count = self.get.call_count
        self.assertFalse(self.step(10).valid)
        self.assertIsNone(self.engine.route)
        self.assertEqual(self.get.call_count, count)

  def test_reject_invalid_route_response(self):
    response = self.get.return_value
    good = response.json.return_value
    steps = good["routes"][0]["legs"][0]["steps"]
    for bad in ([], [{"geometry": {}}], [dict(steps[0], geometry={"coordinates": [point(0)]})],
                [steps[0], dict(steps[1], geometry={"coordinates": [point(0), (0., 95.)]})],
                [steps[0], dict(steps[1], distance=float("nan"))], [dict(steps[0], duration=-1.)]):
      with self.subTest(bad=bad):
        self.engine.recompute_hold = 0
        response.json.return_value = {"routes": [{"legs": [{"steps": bad}]}]}
        self.assertFalse(self.step(10).valid)
        self.assertIsNone(self.engine.route)
        self.assertIsNone(self.engine.route_geometry)
    self.engine.recompute_hold = 0
    response.json.return_value = good
    self.assertTrue(self.step(20).valid)
