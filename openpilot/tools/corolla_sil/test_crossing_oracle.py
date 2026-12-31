"""Cross-check the straight-road benchmark with per-segment swept rectangle clipping."""
import unittest

import numpy as np

from openpilot.tools.corolla_sil.crossing import Crossing, contact_time


def swept_contact(case: Crossing, t: np.ndarray, front: np.ndarray, crossing_x: float) -> float | None:
  """Clip each segment to four nonnegative overlap distances in relative coordinates.

  Use the documented 4.63 x 1.78 m car and 0.60 m square pedestrian.
  Only score overlap in the observed interval at or after appearance.
  """
  def margins(s, x):
    y = case.y0 + case.vy * min(s, case.walk_for)
    dx = x - crossing_x
    return dx + .30, 4.63 + .30 - dx, .89 + .30 - y, .89 + .30 + y

  times, positions = t.tolist(), front.tolist()
  if times[0] >= 0. and min(margins(times[0], positions[0])) >= -1e-12:
    return times[0]
  for i in range(1, len(times)):
    a, b = times[i-1], times[i]
    if b < 0.:
      continue
    speed = (positions[i] - positions[i-1]) / (b - a)
    start = max(a, 0.)
    # A stop between car samples creates two different relative motions.
    ends = (case.walk_for, b) if start < case.walk_for < b else (b,)
    for end in ends:
      left = margins(start, positions[i-1] + speed * (start - a))
      right = margins(end, positions[i-1] + speed * (end - a))
      lo, hi = 0., 1.
      for u, v in zip(left, right, strict=True):
        # Snap arithmetic roundoff at a closed edge, in metres.
        u, v = (0. if abs(z) < 1e-12 else z for z in (u, v))
        if u < 0. and v < 0.:
          break
        if u < 0.:
          lo = max(lo, u / (u - v))
        elif v < 0.:
          hi = min(hi, u / (u - v))
      else:
        if lo <= hi + 1e-12:
          return start + lo * (end - start)
      start = end
  return None


class TestCrossingOracle(unittest.TestCase):
  def check_contact(self, actual, expected):
    if expected is None:
      self.assertIsNone(actual)
    else:
      self.assertIsNotNone(actual)
      self.assertAlmostEqual(actual, expected, delta=1e-9)

  def check_geometry(self, expected, gap, y0, vy, walk_for=2., stop_x=20., first_tick=-100):
    t = np.arange(first_tick, 101) / 100.
    front = np.minimum(10. * t, stop_x)
    case = Crossing("edge", 36, gap, y0=y0, vy=vy, walk_for=walk_for)
    for method in (swept_contact, contact_time):
      with self.subTest(method=method.__name__, case=case):
        self.check_contact(method(case, t, front, gap), expected)

  def test_short_front_and_side_contacts_between_samples(self):
    # Front arrives at 4 ms, person clears at 7 ms or 3 ms. Neither sample overlaps.
    self.check_geometry(.004, .34, 1.183, 1.)
    self.check_geometry(None, .34, 1.187, 1.)
    # Rear clears at 707 ms, person enters at 705 ms or 708 ms.
    self.check_geometry(.705, 2.14, -1.895, 1.)
    self.check_geometry(None, 2.14, -1.898, 1.)

  def test_initial_overlap_and_stationary_car(self):
    self.check_geometry(0., -2., 0., 0.)
    self.check_geometry(None, -5., 0., 0.)  # passed before appearance
    self.check_geometry(.355, 1.4, 1.545, -1., stop_x=2.)
    self.check_geometry(None, 2.301, 1.545, -1., stop_x=2.)

  def test_walker_stops_on_either_edge_before_front_arrives(self):
    for sign in (-1, 1):
      self.check_geometry(.5, 5.3, sign * 1.5, -sign, .31)  # approaching
      self.check_geometry(.5, 5.3, sign * 1., sign, .19)  # leaving
      self.check_geometry(None, 5.3, sign * 1.5, -sign, .309999)
      self.check_geometry(None, 5.3, sign * 1., sign, .190001)

  def test_observation_endpoints(self):
    self.check_geometry(1., 6.5, 1.5, -.31, first_tick=0)  # entering at final sample
    self.check_geometry(None, 6.5, 1.500001, -.31, first_tick=0)
    self.check_geometry(.19, 1., 1., 1., first_tick=19)  # leaving at first sample
    self.check_geometry(None, 1., 1.000001, 1., first_tick=19)
    self.check_geometry(1., 8., 0., 0., first_tick=100)  # only one observed sample

  def test_corner_touch_and_near_miss(self):
    self.check_geometry(.5, 5.3, 1., .38)
    self.check_geometry(None, 5.300001, 1., .38)

  def test_randomized_first_contact(self):
    rng = np.random.default_rng(201911)
    t = np.arange(-10, 201) / 100.
    for i in range(1000):
      speed = np.maximum(0., rng.uniform(0., 25.) + rng.uniform(-6., 2.) * t)
      if i % 3 == 0:
        speed[50:100] = 0.  # include repeated positions and restarting
      front = np.cumsum(speed * .01) + rng.uniform(-10., 40.)
      x = rng.uniform(front[10] - 6., front[-1] + 2.)
      case = Crossing(str(i), 0, x - front[10], y0=rng.uniform(-5., 5.), vy=rng.uniform(-4., 4.) if i % 5 else 0.,
                      walk_for=rng.uniform(0., 3.) if i % 7 else 0.)
      expected = swept_contact(case, t, front, x)
      actual = contact_time(case, t, front, x)
      with self.subTest(case=case):
        self.check_contact(actual, expected)


if __name__ == "__main__":
  unittest.main()
