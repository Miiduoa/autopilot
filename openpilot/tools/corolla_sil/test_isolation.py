import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from openpilot.common.params import Params
from openpilot.tools.corolla_sil.sim import isolated_params


class TestIsolation(unittest.TestCase):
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
