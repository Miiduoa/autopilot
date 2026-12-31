"""Audit the paired depth thresholds on the 19-clip and 17-window control sets."""
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from openpilot.tools.corolla_sil import crossing_other, near_depth, near_other
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


def identity(row):
  return row["seq"], row["start"], row["plant"]


class TestNested(unittest.TestCase):
  def test_no_mixing_frames_windows_or_vehicles(self):
    def case(mid, start=1, plant="slow"):
      scene = SimpleNamespace(key=1, start=start, end=2, speed=5.)
      return scene, (((1.,), ()), mid, ((1., 1., 2.), (1.,))), {"plant": plant}

    lower = case(((1., 1.), ()))
    upper = case(((1., 1., 2.), (1.,)))
    near_other.nested(lower, upper)
    for invalid in (case(((1., 2.), (1.,))), case(((1., 1.), ()), start=0), case(((1., 1.), ()), plant="nominal"),
                    case(((1., 1., 1.), ()))):
      with self.assertRaises(ValueError):
        near_other.nested(lower, invalid)

  def test_reuse_requires_both_schedule_and_vehicle(self):
    def inputs(directory, reports, *, predict=None):
      limit = predict.keywords["limit"] if predict else 0
      scene = SimpleNamespace(key=1, start=1, end=2, speed=5.)
      expanded = ((), (12., 12., 23.))
      mid = ((), tuple(z for z in expanded[1] if z <= limit))
      return [{"seq": 1}], [(scene, (((), ()), mid, expanded), {"plant": plant}) for plant in ("nominal", "slow")]

    def prior(path):
      return [{"seq": "1"}] if path.name == "plane_capture.csv" else [{"plant": "nominal"}, {"plant": "slow"}]

    with patch.object(near_other.plane_other, "cases", inputs), patch.object(near_other.bound_report, "read", prior):
      captures, refs, order, todo = near_other.design(Path("."), Path("."))
    self.assertEqual((len(captures), len(refs), len(order), len(todo)), (3, 2, 6, 6))
    self.assertEqual(order[0][1], order[2][1])
    self.assertNotEqual(order[0][1], order[1][1])
    self.assertNotEqual(order[0][1], order[4][1])
    self.assertEqual(order[0][1][1][1], (12., 12.))


class TestEvidence(unittest.TestCase):
  def test_recovered_hits_and_retained_negatives(self):
    rows = read("near_capture")
    plane = {r["seq"]: r for r in read("plane_capture")}
    for limit, totals in ((15, [1278, 692, 65, 209, 303]), (20, [1338, 692, 68, 244, 323]), (25, [1348, 692, 68, 247, 330])):
      selected = [r for r in rows if int(r["limit_m"]) == limit]
      fields = ("warnings", "hits", "later_hits", "negative_warn", "unmatched_warn")
      self.assertEqual([sum(int(r[k]) for r in selected) for k in fields], totals)
      self.assertEqual({r["seq"] for r in selected if any(r[k] != plane[r["seq"]][k] for k in ("hits", "later_hits"))}, {"16", "17"})

  def test_all_limits_and_denominators(self):
    rows = read("near_capture")
    self.assertEqual(near_depth.LIMITS, (15, 20, 25))
    self.assertEqual([(int(r["limit_m"]), int(r["seq"])) for r in rows],
                     [(m, k) for m in near_depth.LIMITS for k in crossing_other.KEYS])
    earlier = {(r["seq"], r["method"]): r for r in read("crossing_other")}
    for plane in read("plane_capture"):
      key = plane["seq"]
      base, ext = (earlier[key, m] for m in ("original", "proposed"))
      limits = [r for r in rows if r["seq"] == key]
      for r in limits:
        for name in ("frames", "labels", "people", "captures", "matched", "matched_positive", "positive", "later_only",
                     "negative", "unknown", "future_only", "events"):
          self.assertEqual(r[name], ext[name])
        self.assertEqual(int(r["hits"]) + int(r["misses"]), int(r["positive"]))
        self.assertEqual(int(r["exclusive_hits"]), int(r["hits"]) - int(base["hits"]))
        self.assertEqual(int(r["lost"]), sum(int(r[k]) for k in ("lost_early", "lost_later", "lost_clear", "lost_unknown", "lost_unmatched")))
        for field, lost in (("warnings", "lost"), ("hits", "lost_early"), ("later_hits", "lost_later"),
                            ("extended_negative_warn", "lost_clear"), ("extended_unknown_warn", "lost_unknown"),
                            ("unmatched_warn", "lost_unmatched")):
          self.assertEqual(int(r[field]) + int(r[lost]), int(ext[field]))
      for a, b in pairwise((base, plane, *limits, ext)):
        for name in ("warnings", "lateral", "hits", "future_hits", "later_hits", "negative_warn", "unmatched_warn",
                     "extended_negative_warn", "extended_unknown_warn", "extra_frames", "hit_events"):
          self.assertLessEqual(int(a[name]), int(b[name]))

  def test_complete_stress_rows(self):
    plane = read("plane_stress")
    old = {(identity(r), r["method"]): r for r in read("crossing_stress")}
    rows = read("near_stress")
    self.assertEqual(len(plane), 34)
    self.assertEqual(len({identity(r) for r in plane}), 34)
    self.assertEqual([(int(r["limit_m"]), identity(r)) for r in rows],
                     [(m, identity(r)) for m in near_depth.LIMITS for r in plane])
    for prior in plane:
      key = identity(prior)
      initial, ext = old[key, "original"], old[key, "extended"]
      limits = [r for r in rows if identity(r) == key]
      for previous, r in pairwise((prior, *limits)):
        for field in ("initial_kph", "capture_kph", "original_boxes", "extended_extra"):
          self.assertEqual(r[field], prior[field])
        self.assertLessEqual(int(previous["extra_initial"]), int(r["extra_initial"]))
        self.assertLessEqual(int(previous["kept_extra"]), int(r["kept_extra"]))
        self.assertLessEqual(int(r["extra_initial"]), int(r["kept_extra"]))
        self.assertLessEqual(int(r["kept_extra"]), int(prior["extended_extra"]))
        # Schedules are nested at the same delivery time. Equal totals
        # therefore imply exact equality of every delivered multiset.
        if previous["kept_extra"] == r["kept_extra"]:
          self.assertEqual({k: r[k] for k in prior}, {k: previous[k] for k in prior})
        for count, same in (("0", initial), (prior["extended_extra"], ext)):
          if r["kept_extra"] == count:
            for k in r.keys() & same.keys():
              self.assertEqual(r[k], same[k])

  def test_peak_braking_can_rise_despite_fewer_warnings(self):
    rows = read("near_stress")
    for limit, losses, peak, worst in ((15, 22, 9, 15.18110), (20, 24, 8, 17.82987), (25, 26, 8, 17.82987)):
      group = [r for r in rows if int(r["limit_m"]) == limit]
      self.assertEqual(sum(float(r["speed_loss_kph"]) >= .5 for r in group), losses)
      self.assertEqual(sum(float(r["peak_decel"]) >= 2. for r in group), peak)
      self.assertAlmostEqual(max(float(r["speed_loss_kph"]) for r in group), worst)
      self.assertFalse(any(r["contact_id"] or r["gps_contact"] == "True" or r["stop_s"] for r in group))
    key = ("13", "238", "nominal")
    narrow, = [r for r in rows if identity(r) == key and r["limit_m"] == "15"]
    extended, = [r for r in read("crossing_stress") if identity(r) == key and r["method"] == "extended"]
    self.assertLess(int(narrow["kept_extra"]), int(narrow["extended_extra"]))
    self.assertLess(float(extended["peak_decel"]), 2.)
    self.assertGreater(float(narrow["peak_decel"]), 2.)
