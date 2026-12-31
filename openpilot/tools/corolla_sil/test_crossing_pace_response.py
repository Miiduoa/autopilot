"""Boundary checks for the offline close-range synthetic input and timing diagnostics."""
from types import SimpleNamespace
import unittest

import numpy as np

from openpilot.tools.corolla_sil import crossing_pace as study, crossing_pace_response as probe


class TestResponse(unittest.TestCase):
  def test_only_changes_a_near_second_line(self):
    examples = [(study.Input(18., False), 17.8, 1.), (study.Input(22., False), 21., .8),
                (study.Input(None, True), 20., 1.), (study.Input(None, False), 20., 1.),
                (study.Input(22., False), 21.8, .5), (study.Input(22., False), 21.8, .2)]
    for item, x, v in examples:
      self.assertEqual(probe.close_forecast(item, x, v, .25), study.action(item, x, v, .25))
    item = study.Input(22., False)
    for v in (.51, 1., 1.5, 2., 8.):
      a, stop = probe.close_forecast(item, 21.15, v, 0.)
      original, halted = study.action(item, 21.15, v, 0.)
      self.assertEqual(a, -3.)
      self.assertLessEqual(a, original)
      self.assertEqual(stop, halted)

  def test_false_observation_not_in_labels(self):
    for cm, start in probe.EVENTS:
      true = probe.scene(cm, start, 1.5, {})
      false = probe.scene(cm, start, 0., {})
      control = probe.late.Extended(cm, 0, 0., {})
      self.assertEqual(true.geometry[:start+2], false.geometry[:start+2])
      self.assertNotEqual(true.geometry[start+2], false.geometry[start+2])
      self.assertEqual([i for i, x in enumerate(control.geometry) if x != false.geometry[i]], [start+1])
      np.testing.assert_array_equal(control.scene.gt, false.scene.gt)
      self.assertNotEqual(true.scene.gt[-1, 6], false.scene.gt[-1, 6])

  def test_first_loss_with_constant_speed(self):
    time = np.arange(501)/100.
    result = SimpleNamespace(t=time, cols={"v_true": np.ones_like(time), "a_true": np.zeros_like(time), "x": time})
    # Independently step the flat-road model from 1 m/s into maximum simulated braking.
    from openpilot.tools.corolla_sil.plant import CorollaPlant
    plant = CorollaPlant(v0=1.)
    for _ in range(100):
      plant.step(-3.5, True)
    self.assertEqual(plant.v, 0.)
    self.assertEqual(probe.earliest_loss(result, 50, plant.x+1.005), 1.01)
    self.assertIsNone(probe.earliest_loss(result, 50, 4.))


if __name__ == "__main__":
  unittest.main()
