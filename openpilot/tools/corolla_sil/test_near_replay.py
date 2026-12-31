"""Verify pairing, within-trial sharing, adverse cases and continuous-time rescoring."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from openpilot.tools.corolla_sil import near_replay as nr, occupancy_time
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read
from openpilot.tools.corolla_sil.test_occupancy_replay import spans


class TestFamilies(unittest.TestCase):
  def setUp(self):
    self.old = ((1.,), (), ())
    self.more = ((1., 1.), (), ())
    self.full = ((1., 1.), (10.,), ())
    trial = SimpleNamespace(old=SimpleNamespace(depths=self.old), new=SimpleNamespace(depths=self.full))
    self.case = SimpleNamespace(trial=trial)
    self.variants = {n: (self.old, self.more if n < 25 else self.full, self.full) for n in nr.near_depth.LIMITS}

  def test_share_only_on_identical_inputs_within_same_family(self):
    with patch.object(nr.plane_replay, "evaluate", side_effect=[{"id": i} for i in range(4)]) as handler:
      a = nr.evaluate(self.case, self.variants, None)
      b = nr.evaluate(self.case, self.variants, None)
    self.assertEqual(handler.call_count, 4)
    self.assertEqual([r["id"] for r in a+b], [0, 0, 1, 2, 2, 3])
    self.assertEqual([r["same_input_as_m"] for r in a], [None, 15, None])

  def test_reject_changing_baselines_and_non_nested_duplicates(self):
    for wrong in ((self.more, self.more, self.full), (self.old, self.more, self.more),
                  (self.old, ((1.,), (10.,), ()), self.full)):
      with patch.object(nr.plane_replay, "evaluate", return_value={}), self.assertRaises(ValueError):
        nr.evaluate(self.case, {**self.variants, 20: wrong}, None)


class TestNearReplay(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.rows = read("near_replay")
    cls.plane = {r["run"]: r for r in read("plane_replay")}
    cls.prior = {r["run"]: r for r in read("crossing_replay") if r["extended"] == "True"}

  def test_reference_and_all_nested_inputs(self):
    self.assertEqual(len(self.rows), 468)
    self.assertEqual([(r["run"], int(r["limit_m"])) for r in self.rows],
                     [(k, m) for k in self.prior for m in nr.near_depth.LIMITS])
    for key, ref in self.prior.items():
      previous = self.plane[key]
      sources = {}
      for r in (p for p in self.rows if p["run"] == key):
        for field in nr.plane_replay.occupancy_replay.IDENTITY:
          self.assertEqual(r[field], ref[field])
        self.assertEqual(r["extended_extra"], ref["extra_boxes"])
        self.assertEqual(r["original_boxes"], previous["original_boxes"])
        self.assertTrue(int(previous["kept_extra"]) <= int(r["kept_extra"]) <= int(r["extended_extra"]))
        if previous["kept_extra"] == r["kept_extra"]:
          self.assertEqual({k: previous[k] for k in self.plane[key]}, {k: r[k] for k in self.plane[key]})
        self.assertEqual(r["same_input_as_m"], sources.get(r["kept_extra"], ""))
        sources.setdefault(r["kept_extra"], r["limit_m"])
        if r["extended_extra"] == r["kept_extra"]:
          self.assertFalse(r["first_s"])
        if not r["first_s"]:
          for k in r.keys() & ref.keys():
            self.assertEqual(r[k], ref[k])
        previous = r

  def test_contact_outcome_per_pedestrian_and_pose(self):
    for limit in nr.near_depth.LIMITS:
      rows = {r["run"]: r for r in self.rows if int(r["limit_m"]) == limit and r["method"].startswith("approach")}
      self.assertEqual(len(rows), 108)
      self.assertEqual(sum(r["contact"] == "True" for r in rows.values()), 45)
      self.assertEqual(sum(r["gps_contact"] == "True" for r in rows.values()), 48)
      self.assertEqual(sum(r["contact"] == r["gps_contact"] == "True" for r in rows.values()), 38)
      for key in ("139", "140", "142", "143"):
        self.assertEqual(self.plane[key]["contact_id"], "86")
        self.assertEqual((rows[key]["contact"], rows[key]["gps_contact"]), ("False", "False"))
        self.assertAlmostEqual(float(self.plane[key]["wait_s"])-float(rows[key]["wait_s"]), .9)
      self.assertEqual(rows["111"]["contact"], "False")
      self.assertEqual((self.prior["111"]["gps_nearest_id"], rows["111"]["gps_nearest_id"]), ("8", "7"))
      self.assertEqual((rows["108"]["impact_kph"], rows["109"]["impact_kph"]), ("6.91468", "4.94176"))
      self.assertEqual(rows["111"]["gps_impact_kph"], "9.6576")

  def test_independent_score_intervals_and_offset_grids(self):
    earlier = {(r["run"], r["pose"]): r for r in read("occupancy_replay") if r["after"] == "extended"}
    for r in self.rows:
      for prefix, pose in (("", "integrated"), ("gps_", "gps")):
        prev = earlier[r["run"], pose]
        self.assertEqual(r[prefix+"prior_mask"], prev["final_mask"])
        left, right = spans(prev["final_ms"]), spans(r[prefix+"ranges_ms"])
        for k, a, b in (("added_ms", right, left), ("removed_ms", left, right)):
          measured = 1000.*sum(e-s for s, e in occupancy_time.excess(a, b))
          self.assertAlmostEqual(float(r[prefix+k]), measured, delta=.00001)
        mask = "".join(str(int(occupancy_time.includes(right, t/10.))) for t in range(-3, 4))
        self.assertEqual(r[prefix+"mask"], mask)
        grid = r[prefix+"contact_mask"]
        self.assertEqual((len(grid), grid[12], bool(r[prefix+"impact_kph"])), (25, mask[3], mask[3] == "1"))
        if r["method"].startswith("approach"):
          self.assertTrue(all(a <= b for a, b in zip(grid, self.prior[r["run"]][prefix+"contact_mask"], strict=True)))
          self.assertEqual(float(r[prefix+"added_ms"]), 0.)
