"""Time and sign checks for the simulated response to restored stop lines."""
from types import SimpleNamespace
import unittest

import numpy as np

from openpilot.tools.corolla_sil import bound_response as response
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


def trace():
  return SimpleNamespace(t=np.arange(8)/100., cols={k: np.zeros(8) for k in ("a_target", "accel_cmd", "pcm_cmd", "a_true", "v_true", "acc_sent")})


class TestChanges(unittest.TestCase):
  def test_synchronized_reception_and_cutoff(self):
    a, b = trace(), trace()
    a.cols["acc_sent"][4] = b.cols["acc_sent"][4] = 1.
    b.cols["a_target"][1] = 1e-7
    b.cols["a_target"][2:] = -2.
    b.cols["accel_cmd"][3:] = -1.
    b.cols["pcm_cmd"][4:] = -1.
    b.cols["a_true"][5:] = -.5
    b.cols["v_true"][6:] = -.01
    delta = response.changes(a, b, 2, .05)
    self.assertEqual(delta["a_target_ticks"], 4)
    self.assertEqual(delta["a_target_s"], .02)
    self.assertEqual(delta["pcm_cmd_s"], .04)
    self.assertEqual(delta["a_true_s"], .05)
    self.assertIsNone(delta["v_true_s"])
    self.assertEqual(delta["v_true_ticks"], 0)
    b.cols["acc_sent"][4] = 0.
    with self.assertRaises(ValueError):
      response.changes(a, b, 2, .05)

  def test_clock_mismatch_early_change_and_nonfinite_result(self):
    a = trace()
    for name, value in (("a_true", 2.), ("pcm_cmd", -1.), ("v_true", np.nan)):
      b = trace()
      b.cols[name][1] = value
      with self.assertRaises(ValueError):
        response.changes(a, b, 2, .07)
    b = trace()
    b.t[-1] += .01
    with self.assertRaises(ValueError):
      response.changes(a, b, 2, .05)

  def test_intervention_to_first_vehicle_response(self):
    rows = read("bound_response")
    self.assertEqual(len(rows), 6)
    times = {"25": (3.9, 3.9, 3.96), "85": (2.6, 2.61, 2.67), "88": (2.6, 2.61, 2.77)}
    for first, second in zip(rows[:3], rows[3:], strict=True):
      self.assertEqual((first["mode"], second["mode"]), ("extended", "confirmed"))
      self.assertEqual({**first, "mode": "confirmed"}, second)
      action, pcm, body = times[first["run"]]
      self.assertEqual([float(first[k]) for k in ("first_s", "a_target_s", "accel_cmd_s", "pcm_cmd_s", "a_true_s", "v_true_s")],
                       [action, action, action, pcm, body, body])
      self.assertGreater(float(first["end_s"]), body)
      for key in ("model", "a_target", "accel_cmd", "pcm_cmd", "a_true", "v_true"):
        self.assertLess(float(first[key+"_after"]), float(first[key+"_before"]))
      self.assertEqual(int(first["restored_ticks"]), 1 if first["run"] == "25" else 2)
