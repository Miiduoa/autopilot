"""The inventory must partition all current local regression modules, with external suites counted once."""
import tempfile
import unittest
from pathlib import Path

from openpilot.tools.corolla_sil import research_inventory as inventory


class TestInventory(unittest.TestCase):
  def test_no_loss_or_repetition(self):
    groups = inventory.groups()
    names = [s for group in groups.values() for s in group]
    self.assertEqual(len(set(names)), len(names))
    self.assertEqual(set(names), {inventory.PREFIX+p.stem for p in inventory.ROOT.glob("test_*.py")} | set(inventory.EXTERNAL))
    self.assertIn(inventory.PREFIX+"test_crossing_inward", groups["core"])
    self.assertIn(inventory.PREFIX+"test_drive_check_pcs", groups["extended"])
    self.assertIn(inventory.PREFIX+"test_road_model", groups["vision"])
    self.assertIn(inventory.PREFIX+"test_drive_check", groups["long"])

  def test_group_updates_without_importing_code(self):
    with tempfile.TemporaryDirectory() as temp:
      folder = Path(temp)
      for name in inventory.LONG+inventory.EXTENDED+inventory.VISION:
        (folder/(name+".py")).touch()
      (folder/"test_new.py").write_text("raise ValueError()")
      self.assertEqual(inventory.groups(folder)["core"], (inventory.PREFIX+"test_new", *inventory.EXTERNAL))
      (folder/"test_road_model.py").unlink()
      with self.assertRaises(ValueError):
        inventory.groups(folder)


if __name__ == "__main__":
  unittest.main()
