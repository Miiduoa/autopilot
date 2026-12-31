import unittest
from types import SimpleNamespace

from openpilot.tools.corolla_sim.export import records


class TestExport(unittest.TestCase):
  def setUp(self):
    self.case = SimpleNamespace(name="test", tag="follow", group="gas18")
    self.row = {"name": "test", "tag": "follow", "group": "gas18", "crash": False, "min_gap": float("nan"), "min_ttc": 99.}
    self.columns = ("crash", "min_gap", "min_ttc")

  def test_missing_is_never_a_pass(self):
    row, = list(records([self.case], [], self.columns, ["test"]))
    self.assertEqual(row[3:], [False, None, None, None])
    row, = list(records([self.case], [self.row], self.columns))
    self.assertEqual(row[3:], [True, False, None, 99.])

  def test_duplicate_missing_and_inconsistent(self):
    for rows, unscored in (([self.row, self.row], []), ([], []), ([self.row], ["test"]), ([], ["test", "test"])):
      with self.assertRaises(ValueError):
        list(records([self.case], rows, self.columns, unscored))

  def test_bad_contact_and_invalid_scores(self):
    for row in (dict(self.row, crash=True), dict(self.row, min_ttc=float("inf")), dict(self.row, tag="other")):
      with self.assertRaises(ValueError):
        list(records([self.case], [row], self.columns))
