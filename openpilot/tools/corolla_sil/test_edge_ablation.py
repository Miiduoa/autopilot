"""Check exact isolation of the early warning and the rear-vehicle sensitivity experiment."""
from itertools import product
import unittest

import numpy as np

from openpilot.tools.corolla_sil import edge_ablation as ea, edge_rear
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


class TestSplit(unittest.TestCase):
  def test_preexisting_and_out_of_window_reports(self):
    base = np.array([False, False, False, True, False, False])
    full = np.ones_like(base)
    i, (prior, first, other, both) = ea.split(np.array([154, 158, 156, 156, 170, 224]), base, full)
    self.assertEqual(i, 2)
    np.testing.assert_array_equal(prior, base)
    np.testing.assert_array_equal(first & other, base)
    np.testing.assert_array_equal(first | other, full)
    np.testing.assert_array_equal(both, full)
    self.assertEqual(np.flatnonzero(first != prior).tolist(), [i])

  def test_no_pair_tie_or_loss(self):
    a, b = np.array([True, True]), np.array([False, False])
    for frames, base, full in (([160, 160], b, a), ([152, 155], b, a), ([155, 156], a, b)):
      with self.assertRaises(ValueError):
        ea.split(np.array(frames), base, full)


class TestIsolation(unittest.TestCase):
  def test_cross_check_whole_arms(self):
    before = {r["run"]: r for r in read("near_replay") if r["limit_m"] == "20"}
    after = {r["run"]: r for r in read("edge_replay")}
    rows = read("edge_ablation")
    self.assertEqual([(int(r["run"]), r["mode"]) for r in rows], list(product(range(90, 96), ea.MODES)))
    for r in rows:
      self.assertEqual((r["frame"], r["track"], r["person"], r["entry_steps"]), ("159", "29", "9", "-2"))
      self.assertEqual((r["taller"], r["shorter"]), ("True", "False"))
      k = r["run"]
      using_first = r["mode"] in ("first_only", "all")
      target = after[k] if using_first else before[k]
      for field in r.keys() & target.keys():
        self.assertEqual(r[field], target[field])
      self.assertAlmostEqual(float(r["receipt_s"]), .4+float(r["delay_s"]))
      self.assertAlmostEqual(float(r["wait_s"]), float(r["receipt_s"])+(0. if using_first else .7))
      expected = int(after[k]["prior_boxes"])
      if r["mode"] in ("others", "all"):
        expected += int(after[k]["added_boxes"])-1
      self.assertEqual(int(r["boxes"]), expected+int(using_first))

  def test_first_vs_rest(self):
    rows = read("edge_ablation")
    for a, b, c, d in zip(rows[::4], rows[1::4], rows[2::4], rows[3::4], strict=True):
      self.assertEqual({k for k in a if a[k] != c[k] or b[k] != d[k]}, {"mode", "boxes"})
      if a["run"] in ("92", "95"):
        self.assertEqual(a["gps_nearest_id"], "16")
        self.assertTrue(a["gps_contact_s"])
        self.assertFalse(d["gps_contact_s"])
        self.assertGreater(float(d["gps_gap_m"]), 1.)


class TestFollower(unittest.TestCase):
  def test_constant_speed_and_linear_ramp(self):
    for reaction in (.5, 1., 1.5):
      self.assertAlmostEqual(edge_rear.score(np.full(101, 8.), reaction, 2.5)["critical_gap_m"], 0.)
      lead = 12.-np.arange(601)/100.
      result = edge_rear.score(lead, reaction, 2.5)
      self.assertAlmostEqual(result["critical_gap_m"], reaction*(6.-reaction/2.))
      self.assertAlmostEqual(result["min_gap_m"], 10.-result["critical_gap_m"])

  def test_rear_contact_boundaries(self):
    data = read("edge_rear")
    ref, = [r for r in read("edge_replay") if r["run"] == "152"]
    found = set()
    for r, pair in zip(data, product(edge_rear.REACTIONS, edge_rear.BRAKES), strict=True):
      self.assertEqual((float(r["reaction_s"]), float(r["brake"])), pair)
      for p in ("base_", "edge_"):
        self.assertEqual(bool(r[p+"contact_s"]), float(r[p+"critical_gap_m"]) >= 10.)
      if pair == (1.5, 2.5):
        for name in ("base", "edge"):
          for field in ("min_gap_m", "contact_s", "closing_kph"):
            self.assertEqual(r[name+"_"+field], ref["rear_"+name+"_"+field])
      if r["edge_contact_s"] and not r["base_contact_s"]:
        found.add(pair)
    self.assertEqual(found, {(1.25, 1.5), (1.5, 2.5), (1.5, 3.5)})
