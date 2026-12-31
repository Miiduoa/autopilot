"""Preserve the one-report counterexample to the fixed-depth check."""
from itertools import product
from types import SimpleNamespace
import unittest

import numpy as np

from openpilot.tools.corolla_sil import plane_first
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


class TestFirst(unittest.TestCase):
  def test_only_first_warning_changes(self):
    cloud = np.zeros((4, 5))
    cloud[:, 0] = [900, 901, 901, 923]
    check = SimpleNamespace(reference=SimpleNamespace(original=np.array([False, False, True, False]),
                                                     proposed=np.array([False, True, True, True])),
                            selected=np.array([False, False, True, False]))
    saved = check.selected.copy()
    masks = list(plane_first.variants(cloud, check))
    self.assertEqual(len(masks), 4)
    for i, policy, keep, mask in masks:
      self.assertEqual(i, 1)
      np.testing.assert_array_equal(mask, [False, keep, True, policy == "extended"])
    np.testing.assert_array_equal(check.selected, saved)
    check.selected[1] = True
    with self.assertRaises(ValueError):
      list(plane_first.variants(cloud, check))

  def test_reproduction_and_sensitivity(self):
    earlier = {(r["run"], "extended"): r for r in read("crossing_replay") if r["extended"] == "True"}
    earlier.update({(r["run"], "plane"): r for r in read("plane_replay")})
    rows = read("plane_first")
    keys = set(product(plane_first.RUNS, ("extended", "plane"), ("True", "False")))
    for r in rows:
      keys.remove((int(r["run"]), r["rest"], r["keep"]))
      self.assertEqual((r["frame"], r["track"], r["person"]), ("901", "975", "86"))
      selected = r["keep"] == "True"
      if selected == (r["rest"] == "extended"):
        ref = earlier[r["run"], r["rest"]]
        for k in r.keys() & ref.keys():
          self.assertEqual(r[k], ref[k])
      self.assertAlmostEqual(float(r["wait_s"])-float(r["frame901_delivery_s"]), 0. if selected else .9)
      self.assertEqual(bool(r["contact_id"]), not selected and r["run"] in ("139", "140", "142", "143"))
      self.assertEqual(bool(r["gps_contact_id"]), not selected and r["run"] in ("140", "142", "143"))
      if r["contact_id"]:
        self.assertEqual((r["contact_id"], r["contact_type"], r["contact_s"]), ("86", "side", "3.37903"))
    self.assertFalse(keys)

  def test_identical_contact_classification_does_not_imply_same_restart(self):
    paths = {(r["run"], r["rest"], r["keep"]): r for r in read("plane_first")}
    for run, keep in product(plane_first.RUNS, ("False", "True")):
      a, b = (paths[str(run), arm, keep] for arm in ("extended", "plane"))
      for k in ("wait_s", "decel_s", "stop_s", "contact_id", "contact_s", "contact_type",
                "gps_contact_id", "gps_contact_s", "gps_contact_type"):
        self.assertEqual(a[k], b[k])
      for k in ("impact_kph", "gps_impact_kph"):
        if (run, keep) == (140, "False"):
          # Different later observations change speed slightly, even before impact.
          expected = ("5.39876", "5.39878") if k == "impact_kph" else ("5.57891", "5.57892")
          self.assertEqual((a[k], b[k]), expected)
        else:
          self.assertEqual(a[k], b[k])
    self.assertEqual(paths["139", "extended", "True"]["restarts"], "0")
    self.assertEqual(paths["139", "plane", "True"]["restarts"], "1")
