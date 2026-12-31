import math
import unittest

import numpy as np

from openpilot.tools.corolla_sil.plant import NOMINAL, PESSIMISTIC
from openpilot.tools.corolla_sil.route_turns import LANE_WIDTH, VEHICLE_WIDTH, lane_margin, path, quarter_turn, simulate_turn


class TestTurnGeometry(unittest.TestCase):
  def test_signed_quarter_turns(self):
    for radius in (12., 18.):
      for left, sign in ((True, 1), (False, -1)):
        s, k = quarter_turn(radius, left)
        self.assertAlmostEqual(np.trapezoid(k, s), sign * math.pi / 2)
        self.assertTrue(np.all(np.diff(s) > 0))
    with self.assertRaises(ValueError):
      quarter_turn(2., True)

  def test_constant_curvature(self):
    for sign in (1, -1):
      rear, heading = path(np.full(50, math.pi * 12. / 100), np.full(50, sign / 12.))
      self.assertAlmostEqual(rear[-1], 12 + sign * 12j)
      self.assertAlmostEqual(heading[-1], sign * 1j)

  def test_lane_clearance(self):
    reference = np.array([-5j, 0j, 20j])
    rear = np.array([0j, 10j])
    for offset in (0., 0.5, -1., 2.):
      margin = lane_margin(reference, rear + offset, np.full(2, 1j), 2.67)
      self.assertAlmostEqual(margin, (LANE_WIDTH - VEHICLE_WIDTH) / 2 - abs(offset))


class TestTurnReplay(unittest.TestCase):
  def test_curve_speed_comparison(self):
    for radius, left, plant in ((18., True, NOMINAL), (12., False, PESSIMISTIC)):
      with self.subTest(radius=radius, left=left):
        off, on = (simulate_turn(radius, left, enabled, plant) for enabled in (False, True))
        self.assertAlmostEqual(off.entry_kph, 50., delta=1.)
        self.assertLess(on.entry_kph, 30.)
        self.assertGreater(on.ideal_margin, 0.)
        self.assertAlmostEqual(on.ideal_margin, off.ideal_margin, delta=0.01)
        self.assertLess(off.limited_margin, 0.)
        self.assertGreater(on.delayed_margin, off.delayed_margin)
        self.assertLess(on.delayed_margin, on.limited_margin)
        # Document that delay can still carry the axle outside the lane.
        self.assertLess(on.stress_margin, on.delayed_margin)
        self.assertLess(on.stress_margin, 0.)
        # Same speed trace in each pair. Preview cannot overcome excessive
        # speed or a larger-than-anticipated delay on these synthetic turns.
        self.assertLess(off.preview_delayed_margin, 0.)
        if plant == NOMINAL:
          # With no lag the same preview starts turning too early.
          self.assertLess(on.preview_zero_margin, on.limited_margin)
          self.assertLess(on.delayed_margin, 0.)
          self.assertGreater(on.preview_delayed_margin, 0.)
        else:
          # Slower car, tighter turn. Even zero actual delay leaves a crossing.
          self.assertLess(on.preview_zero_margin, 0.)
          self.assertLess(on.preview_delayed_margin, 0.)
        self.assertGreater(on.preview_delayed_margin, on.delayed_margin)
        self.assertAlmostEqual(on.preview_delayed_margin, on.limited_margin, delta=0.05)
        self.assertGreater(on.preview_stress_margin, on.stress_margin)
        self.assertLess(on.preview_stress_margin, 0.)
