"""Guard against unpaired replays, hindsight or silent changes to the reference path."""
from types import SimpleNamespace
import unittest

import numpy as np

from openpilot.tools.corolla_sil import crowd_score, plane_replay as pr
from openpilot.tools.corolla_sil.moving_gate import Selection, Virtual
from openpilot.tools.corolla_sil.moving_replay import Decision
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read
from openpilot.tools.corolla_sil.test_occupancy_replay import spans


class TestReplay(unittest.TestCase):
  def test_submultisets_at_the_same_timestamp(self):
    old = ((1.,), (), (2.,))
    candidate = ((1., 1.), (), (2.,))
    expanded = ((1., 1.), (3.,), (2.,))
    self.assertEqual(pr.count((old, candidate, expanded)), {"original_boxes": 2, "kept_extra": 1, "extended_extra": 2})
    for wrong in (((1.,), (1.,), (2.,)), ((1.,), (3.,), ()), candidate[:-1], ((1., 1., 1.), (), (2.,))):
      with self.assertRaises(ValueError):
        pr.count((old, wrong, expanded))

  def test_equal_selection_despite_changed_candidates(self):
    result = SimpleNamespace(t=np.arange(41)/100., cols={"x": np.arange(41)/10.})
    baseline = Virtual(((10., 20.), (), (2., 30.), (), ()), False, recheck=True)
    current = Selection(baseline)
    log = []
    for i, x in enumerate(result.cols["x"][::5]):
      rows = current.at(i, x)
      log.append(Decision(rows, next((z for z in rows if z > x), None), 0., False))
    self.assertIsNone(pr.divergence(Virtual(((10.,), (), (30.,), (), ()), False, recheck=True), result, log))
    self.assertEqual(pr.divergence(Virtual(((10.,), (), (), (), ()), False, recheck=True), result, log), .2)
    self.assertEqual(pr.divergence(Virtual(((20.,), (), (30.,), (), ()), False, recheck=True), result, log), 0.)
    with self.assertRaises(ValueError):
      pr.divergence(baseline, result, log[:-1])

  def test_fractional_lag_with_independent_nominal_contact(self):
    t = np.arange(61)/100.
    result = SimpleNamespace(t=t, cols={"x": 20.*t, "v_true": np.full(61, 20.)})
    later = SimpleNamespace(t=t, cols={"x": 10.*t, "v_true": np.full(61, 10.)})
    gt = np.zeros((1, 11))
    gt[0, [0, 1, 8]] = [4., 3, 4.8]
    info = pr.timing(gt, result, later)
    self.assertGreater(info["added_ms"], 0.)
    self.assertGreater(info["removed_ms"], 0.)
    self.assertEqual(info["added_person"], 3)
    self.assertAlmostEqual(info["added_speed_kph"], 36.)
    for r, name in ((result, "prior_mask"), (later, "mask")):
      nominal = crowd_score._first_contact(gt, r.cols["x"] + pr.BUMPER, 0.)[0]
      self.assertEqual(info[name][3] == "1", nominal is not None)


class TestPlaneRows(unittest.TestCase):
  def setUp(self):
    self.rows = read("plane_replay")
    self.prior = {r["run"]: r for r in read("crossing_replay") if r["extended"] == "True"}

  def test_pairing_and_no_change_before_divergence(self):
    self.assertEqual(len(self.rows), 156)
    self.assertEqual([r["run"] for r in self.rows], list(self.prior))
    for r in self.rows:
      ref = self.prior[r["run"]]
      for k in pr.occupancy_replay.IDENTITY:
        self.assertEqual(r[k], ref[k])
      self.assertEqual(r["extended_extra"], ref["extra_boxes"])
      self.assertTrue(0 <= int(r["kept_extra"]) <= int(r["extended_extra"]))
      if r["extended_extra"] == r["kept_extra"]:
        self.assertFalse(r["first_s"])
      if not r["first_s"]:
        for k in r.keys() & ref.keys():
          self.assertEqual(r[k], ref[k])
      if not r["first_s"] or float(r["first_s"]) >= float(r["common_end_s"]):
        self.assertEqual((float(r["slower_kph"]), float(r["faster_kph"])), (0., 0.))

  def test_timing_exposure_and_spatial_offsets(self):
    reference = {(r["run"], r["pose"]): r for r in read("occupancy_replay") if r["after"] == "extended"}
    for r in self.rows:
      for prefix, pose in (("", "integrated"), ("gps_", "gps")):
        earlier = reference[r["run"], pose]
        self.assertEqual(r[prefix+"prior_mask"], earlier["final_mask"])
        a = spans(earlier["final_ms"])
        b = spans(r[prefix+"ranges_ms"])
        self.assertEqual(r[prefix+"mask"], "".join(str(int(pr.occupancy_time.includes(b, i/10.))) for i in range(-3, 4)))
        for name, first, other in (("added", b, a), ("removed", a, b)):
          pieces = pr.occupancy_time.excess(first, other)
          self.assertAlmostEqual(float(r[prefix+name+"_ms"]), 1000*sum(q-p for p, q in pieces), delta=.00001)
          if name == "added" and pieces:
            lag = float(r[prefix+"added_lag_ms"])/1000.
            self.assertTrue(pr.occupancy_time.includes(first, lag))
            self.assertFalse(pr.occupancy_time.includes(other, lag))
        self.assertEqual(len(r[prefix+"contact_mask"]), 25)
        self.assertEqual(r[prefix+"mask"][3], r[prefix+"contact_mask"][12])
        self.assertEqual(bool(r[prefix+"impact_kph"]), r[prefix+"mask"][3] == "1")

  def test_adverse_windows_not_silently_removed(self):
    by_run = {r["run"]: r for r in self.rows}
    first = by_run["104"]
    self.assertEqual((first["contact_id"], first["impact_kph"]), ("86", "5.75712"))
    self.assertFalse(first["first_s"])
    second = by_run["111"]
    self.assertEqual((second["first_s"], second["contact"], second["gps_contact"]), ("0.6", "False", "True"))
    self.assertAlmostEqual(float(second["removed_ms"]), 402.97422)
    self.assertAlmostEqual(float(second["gps_impact_kph"]), 9.6576)
