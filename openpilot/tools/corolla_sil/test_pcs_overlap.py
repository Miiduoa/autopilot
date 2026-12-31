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
