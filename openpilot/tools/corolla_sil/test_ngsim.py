"""Synthetic NGSIM tracks. No external dataset required."""
import hashlib
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from openpilot.tools.corolla_sil import ngsim

ROWS = """9 11 1 1118846980000 63.5 200 10 20 7 2 1 0 0 6 0 0 0 9999.99
3 11 2 1118846980000 12.5 104 11 23 15 6 2 40 -1 2 0 0 0 0
3 10 2 1118846979900 11.9 100 10 22 15 6 2 40 0 1 0 0 0 0
"""


def synthetic(text: str) -> np.ndarray:
  data = text.encode("ascii")
  with (patch.object(Path, "read_bytes", return_value=data), patch.object(ngsim, "US101_SHA", hashlib.sha256(data).hexdigest()),
        patch.object(ngsim, "_EXPECTED", (3, 2))):
    return ngsim.load(Path("test.txt"))


class TestNGSIM(unittest.TestCase):
  def test_sorted_unfiltered_native_units(self):
    rows = synthetic(ROWS)
    self.assertEqual(rows.dtype, np.dtype(np.float64))
    np.testing.assert_array_equal(rows, np.array([line.split() for line in reversed(ROWS.splitlines())], dtype=float))

  def test_digest_first(self):
    with patch.object(Path, "read_bytes", return_value=b"changed"), self.assertRaisesRegex(ValueError, "digest"):
      ngsim.load(Path("test.txt"))

  def test_invalid_rows_and_tracks(self):
    for old, new in (("11.9", "nan"), ("12.5", "12.5 0"), ("-1 2", "-1 9"), ("15 6", "0 6"), ("9 11", "9.5 11"),
                     ("6980000", "6980001"), ("3 10 2 1118846979900", "3 11 2 1118846980000"),
                     ("3 10 2", "3 10 3"), ("15 6", "15 7")):
      with self.subTest(old=old, new=new), self.assertRaises(ValueError):
        synthetic(ROWS.replace(old, new, 1))
