"""Apply image errors strictly upstream of tracking and audit all paired replays."""
from itertools import product
import unittest

import numpy as np

from openpilot.tools.corolla_sil import edge_sequence as es
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


class TestImageErrors(unittest.TestCase):
  def setUp(self):
    self.raw = np.array([[f, x, 15., x+4, 30., .85] for f in range(15) for x in (4, 50)])

  def test_multiple_boxes_and_prehistory_only(self):
    old = self.raw.copy()
    t = old[:, 0]
    enabled = (t >= 2) & (t <= 13)
    for mode in es.SEQUENCES:
      result = es.vary(self.raw, 16, 7, 13, mode)
      np.testing.assert_array_equal(self.raw, old)
      np.testing.assert_array_equal(result[:, [0, 1, 3, 4, 5]], old[:, [0, 1, 3, 4, 5]])
      delta = (result - old)[:, 2]
      np.testing.assert_array_equal(delta[~enabled], 0)
      if mode.startswith("seed"):
        self.assertEqual(set(delta), {-2., -1., 0., 1., 2.})
        np.testing.assert_array_equal(result, es.vary(old, 16, 7, 13, mode))
      else:
        for frame, shift in zip(t[enabled], delta[enabled], strict=True):
          expected = {"up": -2., "down": 2., "odd": 2. if frame % 2 else -2., "even": -2. if frame % 2 else 2.,
                      "pulse": 2. if frame in (2, 3, 7, 8, 9, 13) else 0.}
          self.assertEqual(shift, expected[mode])

  def test_single_box_entire_frame_and_timeline(self):
    for mode, n in zip(es.REFERENCE, (2, 2, 1, 0), strict=True):
      rows = es.vary(self.raw, 16, 7, 13, mode)
      obs = es.near_jitter.track(rows, 13)
      self.assertEqual(len(obs), 14)
      self.assertEqual(len(obs[8]), n)
      np.testing.assert_array_equal(rows[rows[:, 0] != 8], self.raw[self.raw[:, 0] != 8])
      if n == 2:
        np.testing.assert_array_equal(rows[16:18, 2], [17. if mode == "single" else 15., 15.])

  def test_bounds_and_bad_inputs(self):
    self.raw[4, 2:5:2] = (0., 1.)
    for mode in es.SEQUENCES:
      box = es.vary(self.raw, 16, 7, 13, mode)[4]
      self.assertTrue(0. <= box[2] < box[4])
    for index, mode in ((4, "up"), (-1, "down"), (16, "random"), (29, "native")):
      with self.assertRaises(ValueError):
        es.vary(self.raw, index, 7, 13, mode)


class TestSequenceEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.rows = read("edge_sequence")
    cls.by_key = {(int(r["run"]), r["mode"]): r for r in cls.rows}

  def test_matrix_and_unmodified_dual_reference(self):
    self.assertEqual(len(self.rows), 66)
    self.assertEqual(list(self.by_key), list(product(es.RUNS, es.ALL_MODES)))
    prior = {r["run"]: r for r in read("near_replay") if r["limit_m"] == "20"}
    edge = {r["run"]: r for r in read("edge_replay")}
    for k in es.RUNS:
      row = self.by_key[k, "native"]
      self.assertEqual(row["altered"], "0")
      for field in es.edge_replay.FIELDS:
        self.assertEqual(row["prior_"+field], prior[str(k)][field])
      for field in row.keys() & edge[str(k)].keys():
        self.assertEqual(row[field], edge[str(k)][field])

  def test_first_box_reproduces_previous_single_frame_study(self):
    ref = {(int(r["run"]), r["top_shift_px"]): r for r in read("near_jitter")}
    for key, mode in product(es.RUNS[1:], es.REFERENCE[:3]):
      row = self.by_key[key, mode]
      prev = ref[key, {"native": "0.0", "single": "2.0", "absent": ""}[mode]]
      self.assertEqual((row["anchor"], row["anchor_track"], row["anchor_prior"]),
                       (prev["frame"], prev["observed_track"], prev["selected"]))
      for field in es.edge_replay.FIELDS:
        if field in prev:
          self.assertEqual(row["prior_"+field], prev[field])

  def test_recovery_requires_a_detection(self):
    for key in (139, 140, 142, 143):
      single = self.by_key[key, "single"]
      self.assertEqual((single["anchor"], single["anchor_prior"], single["anchor_edge"]), ("901", "False", "True"))
      self.assertEqual((single["prior_contact_id"], single["contact"], single["gps_contact"]), ("86", "False", "False"))
      self.assertAlmostEqual(float(single["prior_wait_s"])-float(single["wait_s"]), .9)
      removed = self.by_key[key, "absent"]
      self.assertEqual(removed["impact_kph"], single["prior_impact_kph"])
      self.assertEqual(removed["contact_id"], "86")
      self.assertEqual(removed["deleted"], "1")
      self.assertGreater(int(self.by_key[key, "frame"]["deleted"]), 1)

  def test_detector_wide_drift_and_seeded_noise(self):
    for key in (139, 140, 142, 143):
      self.assertEqual(self.by_key[key, "down"]["anchor_prior"], "True")
      self.assertEqual(self.by_key[key, "odd"]["anchor_edge"], "False")
      self.assertEqual(self.by_key[key, "seed7"]["contact_id"], "86")
      self.assertEqual(self.by_key[key, "seed41"]["contact"], "False")
    for mode in ("frame", "down", "even", "seed7", "seed41"):
      r = self.by_key[111, mode]
      self.assertEqual((r["wait_s"], r["contact_type"], r["contact_id"], r["impact_kph"], r["gps_contact"]),
                       ("2.0", "front", "5", "21.23927", "False"))
    self.assertTrue(all(r["impact_kph"] or r["gps_impact_kph"] for r in self.rows if r["run"] == "111"))

  def test_paired_event_counts_and_first_changes(self):
    for k, expected in (("impact_kph", (33, 29)), ("gps_impact_kph", (27, 24))):
      self.assertEqual(tuple(sum(bool(r[p+k]) for r in self.rows) for p in ("prior_", "")), expected)
    for r in self.rows:
      if r["mode"] != "single":
        for k in ("impact_kph", "gps_impact_kph", "contact_mask", "gps_contact_mask"):
          self.assertEqual(r[k], r["prior_"+k])
      if not r["first_s"]:
        for k in es.edge_replay.FIELDS:
          self.assertEqual(r[k], r["prior_"+k])
      self.assertEqual(float(r["added_ms"])+float(r["gps_added_ms"]), 0.)
      self.assertEqual((r["mask"][3], r["prior_mask"][3]), (r["contact_mask"][12], r["prior_contact_mask"][12]))
