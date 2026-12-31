"""Check two sensor clocks, wrong movement association and paired navigation outcomes."""
from collections import Counter
import csv
from itertools import product
from pathlib import Path
import unittest
from unittest.mock import patch

from openpilot.tools.corolla_sil import turn_agreement as ag
from openpilot.tools.corolla_sil import turn_clearance as tc
from openpilot.tools.corolla_sil import turn_remaining as tr


class TestAgreement(unittest.TestCase):
  def setUp(self):
    network = self.enterContext(patch("requests.sessions.Session.request", side_effect=AssertionError("Unexpected network")))
    self.addCleanup(network.assert_not_called)

  def test_panel_age_duplicate_stale_direction(self):
    left = ag.Lamp(48., "left", 5, True)
    a = ag.Panel(10, (left,))
    b = ag.Panel(13, (ag.Lamp(48., "straight", 8, True), ag.Lamp(60., "left", 12, True), left))
    self.assertEqual([t for t in range(11, 20) if ag.interval((a, b), t, 48.) == (53, 60)], [15, 16, 17])
    for lamps in ((), b.lamps[:2], (left, left), (ag.Lamp(48., "left", 5, False),),
                  (ag.Lamp(48., "left", 6, True),), (ag.Lamp(49.5, "left", 5, True),)):
      self.assertIsNone(ag.interval((a, ag.Panel(13, lamps)), 15, 48.))
    for bad in ((b,), (a, a), (b, a), (ag.Panel(7, (left,)), b)):
      self.assertIsNone(ag.interval(bad, 15, 48.))
    self.assertEqual(ag.status("match", 52, 60, (53, 60)), "pass")
    self.assertEqual(ag.status("match", 52, 61, (53, 60)), "conflict")
    self.assertEqual(ag.status("both", 52, 61, (53, 60)), "pass")
    self.assertEqual(ag.status("both", 53, 61, (53, 60)), "short")

  def test_whole_second_bound_on_both_clocks(self):
    for end, stamp in product((10., 10.25, 10.833333), range(4, 98, 3)):
      frames = [ag.observe(t, 41., 0., end, "ok") for t in (stamp - 3, stamp)]
      bounds = ag.interval(frames, stamp + 2, 48.)
      assert bounds is not None
      lo, hi = bounds
      self.assertTrue(lo < 10. * end <= hi)
      self.assertIn(hi - lo, (3, 7))
    with self.assertRaises(ValueError):
      ag.observe(2, 41., 0., 10., "ok")

  def test_shared_wrong_plan_indistinguishable_until_update(self):
    for tick in (145, 148, 151, 154, 157):
      early = ag.observe(tick, 41., 14.25, 16.5, "shared")
      long = ag.observe(tick, 41., 14.25, 20.25, "ok")
      self.assertEqual(early.lamps[1], long.lamps[1])
    corrected = ag.observe(160, 41., 14.25, 16.5, "shared")
    self.assertEqual(corrected.lamps[1].seconds, 1)

  def test_preserves_original_veto_and_rejects_excess_time(self):
    base, match, both = (ag.replay(4., "later", "rolling", None, "bias", arm) for arm in ag.ARMS)
    self.assertEqual((base["outcome"], match["outcome"], both["outcome"]), ("late", "signal_help", "signal_help"))
    self.assertEqual((match["first"], both["first"]), ("conflict", "short"))
    for row in (base, match, both):
      self.assertEqual((row["withdraw_s"], row["cause"], row["try_s"]), (10.4, "sight", 12.7))
      self.assertEqual((row["lo_s"], row["hi_s"]), (13.4, 14.1))

  def test_interval_can_retreat_without_a_fault(self):
    for tick, expected in ((212, (238, 245)), (225, (233, 240))):
      end = 43. / 3. + 9.5
      last = (tick - 3) // 3 * 3 + 1
      frames = [ag.observe(t, 41., 0., end, "ok") for t in (last - 3, last)]
      self.assertEqual(ag.interval(frames, tick, 48.), expected)
    both, padding = (ag.replay(3., "clean", "long", 1.5, "ok", arm) for arm in ("both", "padding"))
    self.assertEqual((both["release_s"], both["withdraw_s"], both["cause"]), (21.2, 22.5, "short"))
    self.assertAlmostEqual(both["past_m"], 1.33)
    self.assertEqual((padding["outcome"], padding["release_s"]), ("signal_help", None))

  def test_wrong_direction_and_one_bad_sample(self):
    for fault, expected in (("turn", "signal_help"), ("alias", "late"), ("slow", "signal_help"), ("shared", "late")):
      self.assertEqual(ag.replay(4., "later", "brief", None, fault, "both")["outcome"], expected)
    bad, wait = (ag.replay(4., "later", "long", None, "blink", arm) for arm in ("both", "settle"))
    self.assertEqual((bad["cause"], bad["withdraw_s"], bad["outcome"]), ("missing", 16.2, "overrun"))
    self.assertAlmostEqual(bad["past_m"], .88)
    self.assertEqual(wait["outcome"], "signal_help")
    self.assertAlmostEqual(wait["margin_m"], 1.82)

  def test_timing_failure_with_common_wrong_direction(self):
    a = ag.replay(4., "later", "brief", None, "alias", "settle")
    with patch.dict(tr.SCHEDULES, ag.CUTS):
      b = ag.replay(4., "later", "cut250", None, "alias", "settle")
    self.assertEqual((a["withdraw_s"], b["withdraw_s"]), (16.9, 17.1))
    self.assertEqual((a["outcome"], b["outcome"]), ("signal_help", "late"))
    self.assertAlmostEqual(a["margin_m"], 0.)
    self.assertAlmostEqual(b["past_m"], .88)


class TestAgreementEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    def read(name):
      path = Path(__file__).resolve().parents[3] / f"docs/altis/research/turn_{name}.csv"
      with path.open(newline="") as f:
        return list(csv.DictReader(f))
    cls.rows, cls.extra = read("agreement"), read("agreement_extra")
    cls.previous = {(r["scene"], r["v"], r["road"], r["offset"], r["arm"]): r for r in read("remaining")}

  def test_previous_rows_and_grid(self):
    expected = set()
    for plan, v, road in product(("rolling", "long", "brief"), ("3.0", "4.0"), tc.ty.ROADS):
      for offset in tr.SUBSET if plan == "brief" else (None, *tc.OFFSETS):
        faults = ag.SHORT if plan == "brief" else ag.MAIN
        if plan == "long" and offset is None:
          faults += ag.FAULTS
        expected.update((plan, v, road, "" if offset is None else str(offset), f, a) for f, a in product(faults, ag.ARMS))
    self.assertEqual(len(self.rows), 1164)
    for r in self.rows:
      key = tuple(r[k] for k in ("scene", "v", "road", "offset"))
      expected.remove((*key, r["fault"], r["arm"]))
      self.assertFalse(r["contact_s"])
      if r["arm"] == "radio" and r["fault"] not in ag.WRONG:
        source = {"bias": "bias", "ghost": "ghost", "slow": "slow", "shared": "slow"}.get(r["fault"], "valid")
        prior = self.previous[(*key, source)]
        for field in r.keys() & prior.keys() - {"arm"}:
          self.assertEqual(r[field], prior[field])
    self.assertFalse(expected)

  def test_paired_outcomes(self):
    for fault in ag.MAIN:
      rows = [r for r in self.rows if r["fault"] == fault and r["scene"] != "brief"]
      radio, match, both = ([r["outcome"] for r in rows if r["arm"] == arm] for arm in ag.ARMS)
      pairs = Counter(zip(radio, both, strict=True))
      self.assertEqual((pairs["arrived", "overrun"], pairs["arrived", "arrived"], pairs["arrived", "signal_help"]), (1, 8, 1))
      self.assertEqual(pairs["late", "signal_help"], 0 if fault == "ok" else 5)
      self.assertEqual(match, both if fault == "ok" else ["signal_help"] * 80)

  def test_extra_comparisons(self):
    counts = Counter()
    for r in self.extra:
      self.assertEqual(sum(int(r[k]) for k in ("arrived", "signal_help", "overrun", "late", "contact")), int(r["n"]))
      self.assertEqual(r["contact"], "0")
      for k in ("arrived", "signal_help", "overrun", "late"):
        counts[r["scene"], r["fault"], r["arm"], k] += int(r[k])
    self.assertEqual(sum(counts.values()), 856)
    for fault, arm in product(ag.MAIN, ag.EXTRA):
      self.assertEqual(counts["long", fault, arm, "arrived"], 8)
    for scene in ag.CUTS:
      self.assertEqual(counts[scene, "alias", "settle", "late"], 4)
    self.assertEqual(counts["long", "blink", "padding", "overrun"], 3)
    self.assertEqual(counts["long", "blink", "settle", "signal_help"], 4)
