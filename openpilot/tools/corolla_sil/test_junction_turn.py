"""Independent rectangle clipping, replay timing and paired evidence for TURN.md."""
from itertools import pairwise, product
import unittest

import numpy as np

from openpilot.tools.corolla_sil import junction_turn_geometry as geo, junction_turn_score as score
from openpilot.tools.corolla_sil.test_junction_evidence import load


def clips(rear: complex, heading: complex, half: float = .30) -> bool:
  """Segment clipping against a square at the origin, independent of the SAT projections."""
  center = -rear/heading
  if -.95 <= center.real <= 3.68 and abs(center.imag) <= .90:
    return True
  corners = [-.95-.90j, 3.68-.90j, 3.68+.90j, -.95+.90j, -.95-.90j]
  for start, end in pairwise([rear + heading*p for p in corners]):
    low, high = 0., 1.
    delta = end-start
    for coordinate, step in ((start.real, delta.real), (start.imag, delta.imag)):
      if step == 0.:
        if abs(coordinate) > half:
          low = 2.
        continue
      a, b = sorted(((-half-coordinate)/step, (half-coordinate)/step))
      low, high = max(low, a), min(high, b)
    if low <= high:
      return True
  return False


class TestTurnGeometry(unittest.TestCase):
  def test_road_stations(self):
    np.testing.assert_allclose(geo.crossing(41.), (41., 1.+0j), atol=1e-9)
    self.assertAlmostEqual(np.angle(geo.crossing(60.)[1]), -(60.-44.-2.5)/12)
    exit_point, tangent = geo.crossing(score.EXIT)
    self.assertAlmostEqual(abs(tangent+1j), 0.)
    self.assertAlmostEqual(exit_point.real-44., -exit_point.imag)
    self.assertAlmostEqual(geo.crossing(score.EXIT+5.)[0], exit_point-5j)

  def test_rectangle_intersections_and_tangent(self):
    rng = np.random.default_rng(4100)
    rear = rng.uniform(-4., 4., 1000) + 1j*rng.uniform(-4., 4., 1000)
    heading = np.exp(1j*rng.uniform(-np.pi, np.pi, len(rear)))
    lo, hi = geo.lateral(rear, heading, .3)
    expected = [clips(z, h) for z, h in zip(rear, heading, strict=True)]
    np.testing.assert_array_equal((lo <= 0.) & (hi >= 0.), expected)
    lo, hi = geo.lateral(np.array([1.25+0j, 1.251+0j]), np.ones(2, dtype=complex), .30)
    np.testing.assert_allclose([lo[0], hi[0]], [-1.2, 1.2])
    self.assertGreater(lo[1], hi[1])

  def test_pause_and_endpoint_clipping(self):
    t = np.arange(3001)*.01
    x = 4.1*(np.minimum(t, 9.5)+np.maximum(0., t-11.5))
    speed = np.where((t >= 9.5) & (t <= 11.5), 0., 4.1)
    trace = score.replay_path(t, x, speed, geo.CURVE, "TOYOTA_COROLLA_TSS2", .12)
    m = geo.motion(t, x, trace)
    self.assertAlmostEqual(m.t[-1], 2.+geo.END/4.1)
    np.testing.assert_allclose(m.rear[950:1151], 4.1*9.5)
    start, end = (41.-3.68-.30)/4.1-1., (41.+.95+.30)/4.1+3.
    np.testing.assert_allclose(score.proxy(m, 41.), (start, end))
    for sign in (1, -1):
      r = score.compare(m, 41., sign)
      self.assertLessEqual(r["possible_first_s"], start)
      self.assertGreaterEqual(r["witness_first_s"], start)
      self.assertLessEqual(r["witness_last_s"], end)
      self.assertGreaterEqual(r["possible_last_s"], end)
      self.assertEqual((r["miss"], r["over"]), (0, 0))

  def test_outer_bound_covers_between_sample_contact(self):
    # In 10 ms the car just enters at the very end, after the sole midpoint.
    t = np.array([6., 6.01])
    x = np.array([37., 37.03])
    m = geo.Motion(t, x, x.astype(complex), np.ones(2, dtype=complex), np.zeros(1))
    self.assertTrue(clips(complex(x[-1]-41.), 1.+0j))
    s = geo.samples(m, 41., 1)
    for outer in (False, True):
      lo, hi = s.intervals(1, outer)
      self.assertEqual(lo[0] <= t[-1] <= hi[0], outer)
    with self.assertRaises(ValueError):
      geo.connected(np.array([1., 3.]), np.array([2., 4.]))


class TestTurnEvidence(unittest.TestCase):
  def test_complete_grid_and_paired_witnesses(self):
    fields = ("plant", "onset_ms", "method", "delay_s", "section", "direction")
    rows = load("junction_turn", fields)
    expected = {(p, str(ms), *key) for (p, ms), key in product(score.CASES,
                product(score.METHODS, ("0.12", "0.32"), score.SECTIONS, ("to_left", "to_right")))}
    self.assertEqual(set(rows), expected)

    def ids(row, start="witness_first_s", end="witness_last_s"):
      return {i for i in range(16, 113) if float(row[start]) <= i/4 <= float(row[end])}

    for key, r in rows.items():
      p, ms, method, delay, section, direction = key
      base = rows[p, ms, method, "0.12", section, direction]
      prior, actual = ids(base), ids(r)
      predicted = ids(r, "proxy_first_s", "proxy_last_s")
      self.assertEqual(predicted, ids(base, "proxy_first_s", "proxy_last_s"))
      self.assertEqual(actual, ids(r, "possible_first_s", "possible_last_s"))
      for first, last in (("possible_first_s", "witness_first_s"), ("witness_last_s", "possible_last_s")):
        self.assertTrue(0. <= float(r[last])-float(r[first]) <= .00101)
      counts = (predicted, actual, actual-predicted, predicted-actual, actual-prior, prior-actual)
      for k, values in zip(("proxy_hits", "body_hits", "miss", "over", "delay_added", "delay_removed"), counts, strict=True):
        self.assertEqual(int(r[k]), len(values))
      self.assertEqual(bool(r["witness_s"]), bool(actual-predicted))
      if actual-predicted:
        self.assertEqual(float(r["miss_center_s"]), min(actual-predicted)/4.)
        # Transform the pedestrian center from the rear axle to the
        # crossing axes. Allow for rounded CSV coordinates and heading.
        local = complex(float(r["person_forward_m"]), float(r["person_left_m"]))
        rot = np.exp(1j*np.radians(float(r["yaw_vs_road_deg"])))
        self.assertTrue(clips(-local*rot, rot, .30002))
      if section == "before":
        self.assertEqual(predicted, actual)

    for delay, totals in (("0.12", (628, 625, 19, 22, 0, 0)), ("0.32", (628, 625, 122, 125, 103, 103))):
      group = [r for r in rows.values() if r["delay_s"] == delay and r["section"] != "before"]
      self.assertEqual(len(group)*len(score.TIMES), 4656)
      keys = ("proxy_hits", "body_hits", "miss", "over", "delay_added", "delay_removed")
      self.assertEqual(tuple(sum(int(r[k]) for r in group) for k in keys), totals)
