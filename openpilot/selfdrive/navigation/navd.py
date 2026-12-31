#!/usr/bin/env python3
import os

import numpy as np
import requests

import openpilot.cereal.messaging as messaging
from openpilot.common.api import API_HOST, Api
from openpilot.common.params import Params
from openpilot.common.realtime import Ratekeeper
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.navigation.helpers import latest_gps_source, valid_coordinates
from openpilot.selfdrive.navigation.route import along_path, local_meters, nearest_segment

REROUTE_DISTANCE = 25
MANEUVER_TRANSITION_THRESHOLD = 10
ARRIVAL_TOLERANCE = 5.0  # meters to the requested destination, tighter than the reroute radius
REROUTE_COUNTER_MIN = 3
ROUTE_RESEND_PERIOD = 10  # updates (seconds); a restarted mapsd gets the route within this
RECOMPUTE_HOLD = 10  # updates (seconds) between route requests


def step_geometry(step) -> np.ndarray:
  for field in ('distance', 'duration'):
    value = step[field]
    if type(value) not in (int, float) or not 0 <= value < float('inf'):
      raise ValueError(f"Invalid route step {field}")
  points = step['geometry']['coordinates']
  if len(points) < 2 or not all(valid_coordinates(*p) for p in points):
    raise ValueError("Invalid route geometry")
  if not isinstance(step['bannerInstructions'], list):
    raise ValueError("Invalid route banners")
  return np.array(points, dtype=np.float64)


def set_banner(instruction, banners, distance_to_maneuver):
  """Fill the banner fields from the banner to show now: the last one still ahead of the ego, else the first."""
  if not banners:
    return
  banner = next((b for b in reversed(banners) if distance_to_maneuver < b['distanceAlongGeometry']), banners[0])
  instruction.showFull = distance_to_maneuver < banner['distanceAlongGeometry']
  primary = banner['primary']
  instruction.maneuverPrimaryText = primary.get('text') or ''
  instruction.maneuverType = primary.get('type') or ''
  instruction.maneuverModifier = primary.get('modifier') or ''
  if banner.get('secondary') is not None:
    instruction.maneuverSecondaryText = banner['secondary']['text']


class RouteEngine:
  def __init__(self, sm, pm, params=None):
    self.sm = sm
    self.pm = pm
    self.params = params if params is not None else Params()

    self.last_position = None  # (longitude, latitude)
    self.last_bearing = None

    self.nav_destination = None
    self.visited_destination = False
    self.previous_fix = None
    self.outgoing_start: float | None = None
    self.step_idx = None
    self.route = None
    self.route_geometry = None  # an (n, 2) array of (longitude, latitude) per step

    self.recompute_hold = 0
    self.reroute_counter = 0

    self.mapbox_token = os.environ.get("MAPBOX_TOKEN")
    self.api = Api(self.params.get("DongleId")) if self.mapbox_token is None else None
    self.mapbox_host = "https://api.mapbox.com" if self.mapbox_token is not None else API_HOST.rstrip('/') + '/v1/nav'

  def update(self):
    self.sm.update(0)

    source = latest_gps_source(self.sm)
    if source is not None:
      gps = self.sm[source]
      self.last_position, self.last_bearing = (gps.longitude, gps.latitude), gps.bearingDeg
    route = self.route
    try:
      self.recompute_route(gps_ok=source is not None)
      # A route request can outlast the GPS fix. Keep the route, but suppress
      # turn guidance until we have a fresh position again.
      self.send_instruction(gps_ok=source is not None and latest_gps_source(self.sm) == source)
    except Exception:
      cloudlog.exception("navd.failed_to_compute")
      self.clear_route()
      self.send_instruction(gps_ok=False)
    # mapsd dedupes repeats, so a periodic resend is how a restarted mapsd gets the route
    if self.route is not route or self.sm.frame % ROUTE_RESEND_PERIOD == 0:
      self.send_route()

  def requested_destination(self) -> tuple[float, float] | None:
    destination = self.params.get("NavDestination")
    if isinstance(destination, dict) and valid_coordinates(destination.get('longitude'), destination.get('latitude')):
      return destination['longitude'], destination['latitude']
    return None

  def recompute_route(self, gps_ok: bool):
    destination = self.requested_destination()
    # Never use a previous destination's route while waiting for a fix or a reroute.
    if destination is None or (self.nav_destination is not None and destination != self.nav_destination):
      self.clear_route()
      self.recompute_hold = 0
    if destination is None or self.last_position is None or not gps_ok:
      return

    self.recompute_hold -= 1
    if self.should_recompute() and self.recompute_hold <= 0:
      self.recompute_hold = RECOMPUTE_HOLD
      self.calculate_route(destination)
      self.reroute_counter = 0
      # The destination can change while the blocking request is in flight.
      if self.requested_destination() != destination:
        self.clear_route()
        self.recompute_hold = 0

  def calculate_route(self, destination):
    assert self.last_position is not None
    cloudlog.warning(f"Calculating route {self.last_position} -> {destination}")
    self.nav_destination = destination

    lang = self.params.get('LanguageSetting')
    if lang is not None:
      lang = lang.replace('main_', '')

    token = self.mapbox_token
    if self.api is not None:
      token = self.api.get_token()

    params = {
      'access_token': token,
      'geometries': 'geojson',
      'overview': 'full',
      'steps': 'true',
      'banner_instructions': 'true',
      'alternatives': 'false',
      'language': lang,
    }
    if self.last_bearing is not None:
      params['bearings'] = f"{(self.last_bearing + 360) % 360:.0f},90;"

    coords_str = ';'.join(f'{lon},{lat}' for lon, lat in (self.last_position, destination))
    url = self.mapbox_host + '/directions/v5/mapbox/driving-traffic/' + coords_str
    try:
      resp = requests.get(url, params=params, timeout=10)
      if resp.status_code != 200:
        cloudlog.event("API request failed", status_code=resp.status_code, text=resp.text, error=True)
      resp.raise_for_status()

      r = resp.json()
      if len(r['routes']):
        route = r['routes'][0]['legs'][0]['steps']
        if not isinstance(route, list) or not route:
          raise ValueError("Missing route steps")
        # Validate the entire response before replacing either half of the route.
        geometry = [step_geometry(step) for step in route]
        self.route, self.route_geometry = route, geometry
        self.step_idx = 0
        self.visited_destination = False
        self.previous_fix = None
        self.outgoing_start = None
      else:
        cloudlog.warning("Got empty route response")
        self.clear_route()

    except (requests.exceptions.RequestException, ValueError, TypeError, KeyError, IndexError):
      cloudlog.exception("failed to get route")
      self.clear_route()

  def step_projection(self) -> tuple[int, float, float, float | None]:
    """Return step, along-track progress, deviation and optional unconfirmed outgoing progress."""
    assert self.route is not None and self.route_geometry is not None and self.last_position is not None and self.step_idx is not None
    progress, deviation = along_path(self.route_geometry[self.step_idx], self.last_position)
    current = self.step_idx, progress, deviation
    following = next((i for i in range(self.step_idx + 1, len(self.route)) if self.route[i]['distance'] > 0.), None)
    if following is None:
      return *current, None

    # Moving away from a turn does not establish that the turn was taken.
    outgoing = self.route_geometry[following]
    along, lateral = along_path(outgoing, self.last_position)
    threshold = min(MANEUVER_TRANSITION_THRESHOLD, self.route[following]['distance'] / 2.)
    if lateral >= deviation or lateral > threshold or along < threshold:
      return *current, None
    if self.route[self.step_idx]['distance'] - progress > REROUTE_DISTANCE:
      # A hairpin can put us back beside the previous leg after GPS recovery.
      # Accumulate forward travel across fixes so a slow vehicle can also
      # confirm the leg. Suppress stale guidance while the match is ambiguous.
      start = along if self.outgoing_start is None else min(self.outgoing_start, along)
      if along - start < threshold - 1e-6:
        return *current, start
    return following, along, lateral, None

  def send_instruction(self, *, gps_ok: bool = True):
    msg = messaging.new_message('navInstruction', valid=True)

    if not gps_ok or self.step_idx is None:
      self.previous_fix = None
      self.outgoing_start = None
      msg.valid = False
      self.pm.send('navInstruction', msg)
      return

    assert self.route is not None and self.last_position is not None and self.nav_destination is not None
    index, along_geometry, deviation, self.outgoing_start = self.step_projection()
    if self.outgoing_start is not None:
      self.previous_fix = None
      msg.valid = False
      self.pm.send('navInstruction', msg)
      return
    if index != self.step_idx:
      self.step_idx = index
      self.recompute_hold = self.reroute_counter = 0

    previous = self.previous_fix
    self.previous_fix = self.last_position if deviation <= REROUTE_DISTANCE else None
    step = self.route[self.step_idx]
    distance_to_maneuver_along_geometry = max(0., step['distance'] - along_geometry)
    future = self.route[self.step_idx + 1:]
    if not any(s['distance'] for s in future):
      # Some route responses end with an extra zero-distance arrival marker.
      # Only a fresh observation near the requested destination on the final
      # leg permits clearing it later. A missed turn must preserve the request.
      position = local_meters(self.last_position, self.nav_destination)
      if (deviation <= REROUTE_DISTANCE and distance_to_maneuver_along_geometry <= MANEUVER_TRANSITION_THRESHOLD and
          np.linalg.norm(position) <= REROUTE_DISTANCE):
        # At 1 Hz the vehicle may cross the destination between two fixes.
        # Do not interpolate across a reported GPS outage or off-route fix.
        start = local_meters(previous, self.nav_destination) if previous is not None else position
        _, _, closest = nearest_segment(start[None], position[None], np.zeros(2))
        if closest <= ARRIVAL_TOLERANCE:
          self.visited_destination = True
      elif self.visited_destination and np.linalg.norm(position) > REROUTE_DISTANCE:
        if self.requested_destination() == self.nav_destination:
          self.params.remove("NavDestination")
        self.clear_route()
        msg.valid = False
        self.pm.send('navInstruction', msg)
        return

    if deviation > REROUTE_DISTANCE:
      msg.valid = False
      self.pm.send('navInstruction', msg)
      return

    # Banner instructions are for the following maneuver step, don't use empty last step
    banner_step = step
    if not len(banner_step['bannerInstructions']) and self.step_idx == len(self.route) - 1:
      banner_step = self.route[max(self.step_idx - 1, 0)]

    # Current instruction
    msg.navInstruction.maneuverDistance = distance_to_maneuver_along_geometry
    set_banner(msg.navInstruction, banner_step['bannerInstructions'], distance_to_maneuver_along_geometry)

    # Total remaining distance and time: the rest of this step, then every step after it
    remaining = distance_to_maneuver_along_geometry / step['distance'] if step['distance'] else 0.
    msg.navInstruction.distanceRemaining = distance_to_maneuver_along_geometry + sum(s['distance'] for s in future)
    msg.navInstruction.timeRemaining = step['duration'] * remaining + sum(s['duration'] for s in future)

    self.pm.send('navInstruction', msg)

  def send_route(self):
    coords = np.concatenate(self.route_geometry) if self.route_geometry is not None else np.empty((0, 2))
    msg = messaging.new_message('navRoute', valid=True)
    msg.navRoute.coordinates = [{'longitude': lon, 'latitude': lat} for lon, lat in coords.tolist()]
    self.pm.send('navRoute', msg)

  def clear_route(self):
    self.route = None
    self.route_geometry = None
    self.step_idx = None
    self.nav_destination = None
    self.visited_destination = False
    self.previous_fix = None
    self.outgoing_start = None
    self.reroute_counter = 0

  def should_recompute(self):
    if self.step_idx is None:
      return True

    assert self.route is not None and self.route_geometry is not None and self.last_position is not None
    # TODO: Check for going wrong way in segment
    if self.step_projection()[2] > REROUTE_DISTANCE:
      self.reroute_counter += 1
    else:
      self.reroute_counter = 0
    return self.reroute_counter > REROUTE_COUNTER_MIN


def main():
  pm = messaging.PubMaster(['navInstruction', 'navRoute'])
  sm = messaging.SubMaster(['gpsLocation', 'gpsLocationExternal'])

  rk = Ratekeeper(1.0)
  route_engine = RouteEngine(sm, pm)
  while True:
    route_engine.update()
    rk.keep_time()


if __name__ == "__main__":
  main()
