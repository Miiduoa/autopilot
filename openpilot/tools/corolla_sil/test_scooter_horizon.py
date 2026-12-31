from dataclasses import replace
import unittest

from openpilot.tools.corolla_sil.scooter_horizon import BASE
from openpilot.tools.corolla_sil.yielding import FRAME, CrossingGate


class TestScooterHorizon(unittest.TestCase):
  def test_positive_finite_horizon(self):
    for invalid in (-1., 0., float("nan"), float("inf")):
      with self.assertRaises(ValueError):
        CrossingGate("predict", horizon=invalid)

  def test_early_loss_at_constant_speed(self):
    camera = replace(BASE.camera, fov_deg=130., blackout=(900, 30000))
    for horizon in (4., 6.):
      flag = []
      gate = CrossingGate("predict", horizon=horizon)
      for ms in range(0, 7000, FRAME):
        v = 30. / 3.6
        x = v * ms / 1000.
        if gate.update(camera.sample(ms, x), x, v) is not None:
          flag.append(ms + camera.delay_ms)
      self.assertEqual(flag, [] if horizon == 4. else list(range(250, 7150, FRAME)))
