import unittest

import numpy as np

from openpilot.tools.corolla_sil.pcs_overlap import overlap, probe


class TestPCSOverlap(unittest.TestCase):
  def test_flag_and_transmission_boundaries(self):
    for active in (False, True):
      r = probe(2, active)
      c = r.cols
      np.testing.assert_array_equal(c["stock_aeb"], active & (r.t >= 3.) & (r.t < 4.))
      self.assertGreater(np.count_nonzero(c["acc_sent"][r.t >= 3.]), 60)
      # Check the diagnostic independently of what future planners request.
      c["pcm_cmd"][:] = -1.
      self.assertEqual(len(overlap(r)), 0)
      indices = np.flatnonzero((r.t >= 3.) & (r.t < 4.) & (c["acc_sent"] > 0))
      c["pcm_cmd"][indices[0]:indices[1]] = 1.  # one new transmission plus held samples
      np.testing.assert_array_equal(overlap(r), indices[:1] if active else [])

  def test_rejected_or_duplicate_transmission_is_not_a_fresh_value(self):
    from opendbc.car.can_definitions import CanData
    from openpilot.tools.corolla_sil.simulated_car import SimulatedCorolla

    car = SimulatedCorolla(v0=10.)
    cmd = CanData(*car.packer.make_can_msg("ACC_CONTROL", 0, {"ACCEL_CMD": 1.}))
    self.assertTrue(car.receive([cmd], 10_000_000))
    self.assertFalse(car.receive([], 20_000_000))
    invalid = CanData(cmd.address, cmd.dat[:-1] + bytes([cmd.dat[-1] ^ 1]), cmd.src)
    with self.assertRaisesRegex(RuntimeError, "invalid ACC_CONTROL"):
      car.receive([invalid], 30_000_000)
    with self.assertRaisesRegex(RuntimeError, "invalid ACC_CONTROL"):
      car.receive([cmd, cmd], 40_000_000)
