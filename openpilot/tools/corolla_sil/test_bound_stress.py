"""Retrospective stress comparisons, including every labeled negative start."""
from collections import Counter
from itertools import product
import unittest

from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


class TestStress(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    fields = ("seq", "start", "plant")
    cls.refs = {tuple(r[k] for k in fields) + (r["method"],): r for r in read("crossing_stress")}
    cls.rows = read("bound_stress")

  def test_matrix_and_no_intervention_metrics(self):
    def key(r):
      return r["seq"], r["start"], r["plant"], r["mode"]

    expected = {(*a, p) for a, p in product(self.refs, ("nearest", "restore")) if a[-1] in ("confirmed", "extended")}
    self.assertEqual(len(self.rows), 136)
    self.assertEqual({(*key(r), r["policy"]) for r in self.rows}, expected)
    for r in self.rows:
      old = self.refs[key(r)]
      self.assertEqual((r["contact_id"], r["gps_contact"], r["stop_s"], r["restarts"]), ("", "False", "", "0"))
      if not r["first_s"]:
        self.assertEqual({k: old[k] for k in old.keys() & r.keys()}, {k: r[k] for k in old.keys() & r.keys()})
      self.assertEqual(r["restored"], "0")
      self.assertEqual(bool(r["first_s"]), int(r["nearer"]) > 0)
    self.assertEqual(Counter((r["mode"], r["policy"]) for r in self.rows if r["first_s"]),
                     {("confirmed", "nearest"): 6, ("extended", "nearest"): 8})

  def test_frozen_stress_thresholds(self):
    for (mode, count), policy in product((("confirmed", 14), ("extended", 28)), ("nearest", "restore")):
      cases = [r for r in self.rows if r["mode"] == mode and r["policy"] == policy]
      self.assertEqual(sum(float(r["speed_loss_kph"]) >= .5 for r in cases), count)
      self.assertEqual(sum(float(r["peak_decel"]) >= 2. for r in cases), 8)
      self.assertEqual(sum(int(r["negative"]) for r in cases), 12)

  def test_taking_nearer_can_change_deceleration_in_either_direction(self):
    changed = []
    for row in self.rows:
      ref = self.refs[row["seq"], row["start"], row["plant"], row["mode"]]
      if row["peak_decel"] != ref["peak_decel"]:
        self.assertEqual(row["policy"], "nearest")
        changed.append(float(row["peak_decel"]) - float(ref["peak_decel"]))
    self.assertGreater(max(changed), .06)
    self.assertLess(min(changed), -.001)
