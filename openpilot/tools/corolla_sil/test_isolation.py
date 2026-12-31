import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from openpilot.common.params import Params
from openpilot.tools.corolla_sil.sim import ClosedLoop, Scenario, isolated_params


class TestIsolation(unittest.TestCase):
  def test_settings_visible_at_start_and_restored_on_error(self):
    with isolated_params():
      params = Params()
      params.put("SpeedLimitMode", 1, block=True)
      scenario = Scenario("param visibility", 1., params={"SpeedLimitMode": 3, "SpeedLimitPolicy": 1, "IsMetric": True})
      loop = ClosedLoop(scenario)
      for k, v in scenario.params.items():
        self.assertEqual(params.get(k), v)
      with patch.object(loop, "_run", side_effect=RuntimeError("test abort")), self.assertRaisesRegex(RuntimeError, "test abort"):
        loop.run()
      self.assertEqual(params.get("SpeedLimitMode"), 1)
      self.assertIsNone(params.get("SpeedLimitPolicy"))
      self.assertIsNone(params.get("IsMetric"))

  def test_leave_caller_logs_and_params_alone(self):
    with TemporaryDirectory() as home, patch.dict(os.environ, LOG_ROOT=home, PARAMS_ROOT=home):
      existing = Path(home, "example")
      existing.write_text("keep")
      with self.assertRaisesRegex(ValueError, "exit"):
        with isolated_params():
          root = Path(os.environ['PARAMS_ROOT'])
          self.assertNotEqual(root, Path(home))
          self.assertTrue(Path(os.environ['LOG_ROOT']).is_relative_to(root))
          self.assertTrue(Path(Params().get_param_path()).is_relative_to(root))
          raise ValueError("exit")
      self.assertFalse(root.exists())
      self.assertEqual(os.environ['LOG_ROOT'], home)
      self.assertEqual(os.environ['PARAMS_ROOT'], home)
      self.assertEqual(existing.read_text(), "keep")
