"""Synthetic countdown ambiguities, causal timing and previous-run audit."""
from collections import Counter
import csv
from dataclasses import replace
from itertools import product
from pathlib import Path
import unittest
from unittest.mock import patch

from openpilot.tools.corolla_sil import turn_permutation as perm

tp = perm.tp


def image(stamp, reverse=False, twin=False, mask="none", d=41.):
  fault, view = ("ok", "lit") if twin else ("alias", "swap")
  end = 19.75 if twin else 16.75
  panel = tp.ag.observe(stamp, d, 14.25, end, fault)
  raw = tp.td.image(panel, d, 14.25, reverse, view)
  board = tp.attach(raw, 14.25, end, reverse, fault, "clear" if twin else "cross")
  return board, perm.paired_image(board, 14.25, 16.75, reverse, twin, mask)


class TestPermutation(unittest.TestCase):
  def setUp(self):
    network = self.enterContext(patch("requests.sessions.Session.request", side_effect=AssertionError("No network")))
    self.addCleanup(network.assert_not_called)

  def test_twins_share_input_despite_different_phases(self):
    # Inspect the complete packet, including decoy labels and image bytes.
    for stamp, reverse, d in product(range(136, 178, 3), (True, False), (18., 41.)):
      original, swapped = image(stamp, reverse, d=d)
      self.assertEqual(original, swapped)
      self.assertEqual(swapped, image(stamp, reverse, True, d=d)[1])
    samples = []
    assess = perm.Permutation.assess

    def record(gate, tick, station, restarting):
      if tick == 159 and restarting:
        samples.append((station, tuple(gate.radio), tuple(gate.frames), tuple(gate.seen), gate.snapshot()))
      return assess(gate, tick, station, restarting)

    with patch.object(perm.Permutation, "assess", record):
      for world in ("cross", "twin"):
        perm.replay(4., "later", "cut250", None, world, "none", "settle", "prior")
    self.assertEqual(len(samples), 2)
    self.assertEqual(samples[0], samples[1])
    self.assertEqual((tp.tc.ty.Phase(14.25, 16.75).color(17., 2.), tp.tc.ty.Phase(14.25, 19.75).color(17., 2.)), ("Y", "G"))

  def test_bound_and_packet_age(self):
    # Peer reports 2 at 15.4 and 15.7, so the joint interval is (16.7, 17.4].
    a, b = image(154)[1], image(157)[1]
    self.assertEqual(tp.inspect(b, 48.), (5, 5, 2))
    for tick in (159, 160, 161):
      self.assertEqual(perm.earliest((a, b), 48., tick), 167)
    for tick in (158, 162):
      self.assertIsNone(perm.earliest((a, b), 48., tick))
    self.assertIsNone(perm.earliest((b, b), 48., 159))
    self.assertIsNone(perm.earliest((a,), 48., 159))
    self.assertIsNone(perm.earliest((image(154, mask="all")[1], b), 48., 159))
    self.assertIsNone(perm.earliest((a, replace(b, sheet=bytes(len(b.sheet)))), 48., 159))

  def test_strict_boundary_and_original_checks(self):
    for arm, padding in (("padding", 7), ("settle", 0)):
      gate = perm.Permutation(4., lambda t, d: None, lambda t, d: 84., arm, "hold", method="unique", rule="watch")
      gate.frames.extend((image(154)[1], image(157)[1]))
      gate.predicted = 167 - padding
      self.assertEqual(gate.assess(159, 48., True), "short")
      gate.predicted -= 1
      self.assertEqual(gate.assess(159, 48., True), "left")
      self.assertEqual(gate.assess(162, 48., True), "invalid")
      self.assertEqual(gate.method, "follow")

  def test_mistaken_and_correct_association(self):
    for rule in perm.RULES:
      wrong, correct = (perm.replay(4., "later", "cut250", None, g, "none", "settle", rule) for g in ("cross", "twin"))
      for row in (wrong, correct):
        self.assertEqual((row["first_s"], row["lower_s"], row["need_s"]), (15.9, 16.7, 18.))
      if rule == "prior":
        self.assertEqual((wrong["outcome"], correct["outcome"]), ("late", "overrun"))
        self.assertEqual(wrong["entry_s"], correct["entry_s"])
        self.assertAlmostEqual(wrong["past_m"], .88)
      else:
        self.assertEqual((wrong["outcome"], correct["outcome"]), ("signal_help", "signal_help"))
        self.assertIsNone(wrong["release_s"])
      hidden = perm.replay(4., "later", "cut250", None, "cross", "all", "settle", rule)
      self.assertEqual(hidden["outcome"], "late")
      self.assertEqual(hidden["lower_s"], 19.7)


class TestPermutationEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    def read(name):
      path = Path(__file__).resolve().parents[3] / f"docs/altis/research/turn_{name}.csv"
      with path.open(newline="") as f:
        return list(csv.DictReader(f))
    cls.rows = read("permutation")
    cls.previous = read("pairing")

  def test_grid_and_unmodified_baselines(self):
    def key(r):
      return tuple(r[k] for k in ("v", "road", "scene", "offset", "arm"))
    previous = {(key(r), r["effect"]): r for r in self.previous if r["method"] == "unique" and
                ((r["view"] == "swap" and r["effect"] == "cross") or (r["view"] == "lit" and r["fault"] == "ok"))}
    grid = set(product(("3.0", "4.0"), ("clean", "later"), perm.settings(), tp.ag.EXTRA, perm.RULES))
    self.assertEqual(len(self.rows), 1056)
    pairs = 0
    for row in self.rows:
      offset = float(row["offset"]) if row["offset"] else None
      case = row["scene"], offset, row["group"], row["mask"]
      grid.remove((row["v"], row["road"], case, row["arm"], row["rule"]))
      self.assertFalse(row["contact_s"])
      if row["rule"] == "prior" and row["mask"] == "none" and row["group"] != "twin":
        old = previous[key(row), "clear" if row["group"] == "ok" else row["group"]]
        for column in old.keys() & row.keys():
          self.assertEqual(row[column], old[column])
        pairs += 1
    self.assertFalse(grid)
    self.assertEqual(pairs, 224)

  def test_corrected_and_lost_arrivals(self):
    for arm, rule in product(tp.ag.EXTRA, perm.RULES):
      rows = [r for r in self.rows if r["arm"] == arm and r["rule"] == rule]

      def outcomes(group, mask="none", rows=rows):
        return Counter(r["outcome"] for r in rows if (r["group"], r["mask"]) == (group, mask))

      self.assertEqual(outcomes("ok"), {"signal_help": 72, "arrived": 8})
      self.assertEqual(outcomes("early" if arm == "padding" else "late"), {"arrived": 1, "overrun": 3})
      self.assertEqual(outcomes("cross", "all"), {"late": 4})
      self.assertEqual(outcomes("twin", "all"), {"arrived": 4})
      if rule == "prior":
        wrong = {"arrived": 16, "late": 8} if arm == "padding" else {"arrived": 4, "late": 16, "signal_help": 4}
        twin = {"arrived": 24} if arm == "padding" else {"arrived": 17, "signal_help": 4, "overrun": 3}
        self.assertEqual(outcomes("cross"), wrong)
        self.assertEqual(outcomes("twin"), twin)
      else:
        for group in ("cross", "twin"):
          self.assertEqual(outcomes(group), {"signal_help": 20, "arrived": 4})
      if arm == "padding":
        self.assertEqual(outcomes("cross", "12"), {"signal_help": 4} if rule == "watch" else {"late": 4})
        self.assertEqual(outcomes("twin", "15"), {"arrived": 1, "overrun": 3} if rule == "watch" else {"arrived": 4})
      if arm == "settle":
        self.assertEqual(outcomes("cross", "21"), {"signal_help": 4} if rule == "watch" else {"late": 4})
        self.assertEqual(outcomes("cross", "24"), {"late": 4})
