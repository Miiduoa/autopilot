"""Verify simulated flat-road reach bounds against independent plant steps."""
from copy import deepcopy
import random
import unittest

from openpilot.tools.corolla_sil import crossing_pace_envelope as audit
from openpilot.tools.corolla_sil import crossing_pace_late as late, plant


class TestBounds(unittest.TestCase):
  def test_valid_extended_stationary_geometry(self):
    for cm in (300, 720):
      sample = late.Extended(cm, 0, 0., {})
      self.assertEqual(sample.geometry[0][1], sample.geometry[-1][1])
      self.assertAlmostEqual(sample.scene.gt[-1, 8]-1.8, 18.+cm/100.)
      with self.assertRaises(ValueError):
        late.Extended(cm, 180, 1.5, {})

  def test_all_uncontrolled_inputs_within_extrema(self):
    rng = random.Random(829)
    for p in (plant.NOMINAL, plant.PESSIMISTIC):
      for v in (0., .5, 2., 9.):
        for start in (-3.5, -.5, 0., 2.):
          base = plant.CorollaPlant(p, v)
          for _ in range(90):
            base.step(start, True)
          for kind in ("random", "braking", "coast", "positive", "restart"):
            vehicle = deepcopy(base)
            end = 400
            entry = rng.choice((25, 45, 60, 90, 180, 210))
            lower, upper = audit.distances(p, vehicle.v, vehicle.a, entry, end)
            for i in range(end):
              request = {"random": rng.uniform(-3.5, 2.), "braking": -3.5, "coast": 0., "positive": 2.,
                         "restart": -3.5 if i < 155 else 2.}[kind]
              vehicle.step(request, kind != "coast")
              if i+1 == entry:
                self.assertLessEqual(vehicle.x-base.x, upper+1e-9)
            self.assertGreaterEqual(vehicle.x-base.x, lower-1e-9)

  def test_independent_step_sums_for_full_response(self):
    for p in (plant.NOMINAL, plant.PESSIMISTIC):
      n = 40
      low, high = audit.distances(p, 8., 0., n, n)
      # Constant request for n ticks starting with zero acceleration. Trapezoidal position integral.
      for tau, limit, travel in ((p.brake_tau, -3.5, low), (p.gas_tau, 2., high)):
        residual = 1.-.01/tau
        correction = sum((n-k+.5)*(1.-residual**k) for k in range(1, n+1))
        self.assertAlmostEqual(travel, .01*n*8.+.0001*limit*p.gain*correction, places=10)

  def test_standstill_and_early_termination(self):
    for p in (plant.NOMINAL, plant.PESSIMISTIC):
      low, high = audit.distances(p, 0., -.01, 70, 210)
      self.assertEqual(low, 0.)
      self.assertGreater(high, 0.)
      self.assertEqual(audit.distances(p, 2., 0., 0, 0), (0., 0.))
      short = audit.distances(p, 4., 0., 50, 50)[0]
      full = audit.distances(p, 4., 0., 50, 300)[0]
      self.assertGreater(full, short)
      self.assertGreater(full, 16./(7.*p.gain))

  def test_bad_state(self):
    for args in ((1., 1.9, 20, 70), (-1., 0., 20, 70), (0., -3.6, 20, 70), (2., 0., 100, 70), (float("nan"), 0., 1, 2)):
      with self.assertRaises(ValueError):
        audit.distances(plant.PESSIMISTIC, *args)

  def test_different_timing_grids(self):
    self.assertEqual(len(audit.STARTS), 191)
    self.assertEqual((audit.STARTS[0], audit.STARTS[-1]), (115, 305))
    case = ("nominal", 2, 240, "pause", 3.)
    self.assertIsNone(audit.compare(*case, 150, {}, "short"))
    self.assertIsNone(audit.compare(*case, 145, {}, "late"))
    self.assertIsNone(audit.compare(*case, 149, {}, "late"))
    self.assertIsNone(audit.compare("slow", *case[1:], 150, {}, "late"))


if __name__ == "__main__":
  unittest.main()
