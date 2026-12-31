"""Paired release comparisons, including cases that get worse."""
from collections import Counter
import unittest

from openpilot.tools.corolla_sil import recovery_change as change
from openpilot.tools.corolla_sil.recovery_single import scenarios
from openpilot.tools.corolla_sil.test_moving_replay_evidence import ROOT, read


def key(row):
  return tuple(row[k] for k in ("kph", "plant", "frame", "range_m"))


class TestReleaseEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.rows = read("recovery_single")
    cls.triples = list(zip(cls.rows[::3], cls.rows[1::3], cls.rows[2::3], strict=True))

  def test_unique_grid_and_unchanged_reference(self):
    self.assertEqual(len(self.triples), 56)
    self.assertEqual(len({key(r) for r, _, _ in self.triples}), 56)
    for (case, previous), group in zip(scenarios(ROOT), self.triples, strict=True):
      base = group[0]
      self.assertEqual([float(r["duration_s"]) for r in group], [0., 1., 3.])
      self.assertEqual((int(base["kph"]), base["plant"], int(base["frame"]), float(base["range_m"])), case)
      self.assertEqual(base["contact_s"], previous["contact_s"])
      self.assertEqual(base["impact_kph"], previous["impact_kph"])
      self.assertEqual(base["ticks"], previous["active_ticks"])
      for row in group:
        self.assertEqual(key(row), key(base))
        for k in ("ticks", "ref_kph", "ref_contact_s", "empty_decel"):
          self.assertEqual(row[k], base[k])
        duration = int(float(row["duration_s"]))
        self.assertEqual(int(row["probe_ticks"]), 20*duration if int(base["ticks"]) else 0)
        self.assertTrue(0 <= int(row["changed_ticks"]) <= int(row["probe_ticks"]))
        self.assertEqual(bool(row["first_reduction_s"]), int(row["changed_ticks"]) > 0)
        if row["first_reduction_s"]:
          elapsed = float(row["first_reduction_s"]) - int(row["frame"])/10.
          self.assertTrue(.4-1e-9 <= elapsed < .4 + duration)
        self.assertAlmostEqual(float(row["impact_kph"])-float(row["ref_kph"]), float(row["delta_kph"]), delta=1.1e-5)
        self.assertAlmostEqual(1000*(float(row["contact_s"])-float(row["ref_contact_s"])), float(row["delta_ms"]), delta=.01001)
        self.assertGreater(float(row["impact_kph"]), 0.)
        self.assertEqual(row["rear_contact"], "False")
        self.assertGreater(float(row["rear_min_m"]), 0.)

  def test_two_comparators_and_rear_gap(self):
    for i, faster, earlier, changed, worse in ((0, 34, 32, 0, 0), (1, 34, 0, 50, 9), (2, 0, 0, 50, 6)):
      arm = self.rows[i::3]
      self.assertEqual(sum(float(r["delta_kph"]) > 0. for r in arm), faster)
      self.assertEqual(sum(float(r["delta_ms"]) < 0. for r in arm), earlier)
      self.assertEqual(sum(int(r["changed_ticks"]) > 0 for r in arm), changed)
      self.assertEqual(sum(float(r["impact_kph"]) > float(b["impact_kph"]) for r, b in zip(arm, self.rows[::3], strict=True)), worse)
    def diff(k):
      return [float(r[k]) - float(b[k]) for b, _, r in self.triples]
    self.assertEqual(sum(v < 0. for v in diff("rear_min_m")), 42)
    self.assertEqual(sum(v > 0. for v in diff("max_loss_kph")), 38)
    self.assertEqual(sum(v < 0. for v in diff("impact_kph")), 44)
    self.assertAlmostEqual(min(diff("rear_min_m")), -.05631)

  def test_phase_sweep_and_delayed_excess_speed(self):
    groups = [t for t in self.triples if t[0]["range_m"] == "38.5" and t[0]["kph"] == "54"]
    self.assertEqual(len(groups), 30)
    for original, short, long in groups:
      self.assertLess(float(original["delta_ms"]), 0.)
      self.assertGreater(float(short["delta_ms"]), 0.)
      self.assertGreater(float(short["delta_kph"]), 0.)
      self.assertLess(float(long["delta_kph"]), 0.)
      self.assertGreater(float(long["max_gain_kph"]), 0.)
      self.assertGreater(float(long["gain_s"]), float(long["contact_s"]))
    row, = [r for _, _, r in groups if r["plant"] == "nominal" and r["frame"] == "10"]
    self.assertEqual([float(row[k]) for k in ("contact_s", "impact_kph", "max_gain_kph", "gain_s")],
                     [3.4497, 53.9714, .09511, 6.1])

  def test_all_regressions_retained_and_differences_balanced(self):
    chosen = list(change.cases(self.rows))
    self.assertEqual(len(chosen), 8)
    replays = read("recovery_change")
    self.assertEqual(Counter(r["plant"] for r in replays if float(r["impact_diff_kph"]) > 0.), {"slow": 6})
    for (base, changed), repeat in zip(chosen, replays, strict=True):
      self.assertEqual(key(base), key(repeat))
      contrast = float(repeat["impact_diff_kph"])
      self.assertAlmostEqual(contrast, float(changed["impact_kph"]) - float(base["impact_kph"]), delta=1.1e-5)
      self.assertAlmostEqual(contrast, float(repeat["common_kph"]) + float(repeat["end_time_effect_kph"]), delta=1.1e-5)
      self.assertAlmostEqual(float(repeat["common_kph"]), float(repeat["negative_kph"])+float(repeat["positive_kph"]), delta=1.1e-5)
      self.assertLessEqual(float(repeat["earlier_contact_s"]), float(changed["contact_s"]))
