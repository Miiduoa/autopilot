"""Offline regressions for shared arrow/digit boards and their known failure modes."""
from collections import Counter
import csv
from dataclasses import replace
from itertools import product
from pathlib import Path
import unittest
from unittest.mock import patch

from openpilot.tools.corolla_sil import turn_pairing as tp


def frame(stamp, reverse=False, fault="ok", view="lit", effect="clear"):
  panel = tp.ag.observe(stamp, 41., 14.25, 20.25, fault)
  image = tp.td.image(panel, 41., 14.25, reverse, view)
  return tp.attach(image, 14.25, 20.25, reverse, fault, effect)


class TestPairing(unittest.TestCase):
  def setUp(self):
    network = self.enterContext(patch("requests.sessions.Session.request", side_effect=AssertionError("No network")))
    self.addCleanup(network.assert_not_called)

  def test_jitter_and_bad_segments(self):
    prefix = bytes(tp.HEIGHT * tp.WIDTH)
    for phase, value in product(range(4), range(100)):
      sheet = prefix + tp.digits((value,) * 3, phase)
      for center, jitter in product((14, 42, 70), (-1, 0, 1)):
        self.assertEqual(tp.read_count(sheet, center + jitter), value or None)
    # Losing the top segment can also produce a valid but different digit.
    self.assertEqual(tp.read_count(prefix + tp.digits((7, 0, 0), 1, 0), 14), 1)
    self.assertIsNone(tp.read_count(prefix + tp.digits((6, 0, 0), 1, 0), 14))
    with self.assertRaises(ValueError):
      tp.read_count(prefix, 14)
    with self.assertRaises(ValueError):
      tp.read_count(prefix + prefix, 7)

  def test_shared_image_independent_of_claimed_slot(self):
    for reverse in (False, True):
      clear = frame(145, reverse)
      alias = frame(145, reverse, "alias", "swap")
      self.assertEqual(clear.sheet, alias.sheet)
      self.assertEqual(tp.inspect(clear, 48.), (6, 6, 9))
      self.assertEqual(tp.inspect(alias, 48.), (9, 6, 9))
      self.assertEqual(tp.inspect(frame(145, reverse, "alias", "swap", "echo"), 48.), (9, 9, 9))
      self.assertEqual(tp.inspect(frame(145, reverse, "alias", "swap", "cross"), 48.), (9, 9, 6))
      shuffled = replace(clear, lamps=clear.lamps[::-1], centers=clear.centers[::-1])
      self.assertEqual(tp.inspect(clear, 48.), tp.inspect(shuffled, 48.))
      with self.assertRaises(ValueError):
        tp.inspect(alias, 40.)

  def test_both_frames_and_previous_veto(self):
    gate = tp.Pairing(4., lambda t, d: None, lambda t, d: 84., "padding", "hold", method="local")
    gate.frames.extend((frame(154, effect="blank"), frame(157)))
    self.assertEqual(gate.assess(158, 48., True), "invalid")
    self.assertIsNone(gate.probe)
    self.assertEqual(gate.assess(159, 48., True), "blank")
    gate.frames.append(frame(160))
    self.assertEqual(gate.assess(162, 48., True), "left")
    gate.frames.append(frame(163, fault="alias"))
    self.assertEqual(gate.assess(165, 48., True), "up")
    self.assertEqual(gate.assess(168, 48., True), "invalid")

  def test_closed_loop_pairs(self):
    for effect, expected in (("clear", ("late", "signal_help", "signal_help")), ("echo", ("late", "late", "signal_help")),
                             ("cross", ("late", "late", "late"))):
      for policy, outcome in zip(tp.METHODS, expected, strict=True):
        row = tp.replay(4., "later", "cut250", None, "alias", "swap", effect, "settle", policy)
        self.assertEqual(row["outcome"], outcome)
        if outcome == "late":
          self.assertEqual((row["release_s"], row["withdraw_s"], row["color"]), (15.9, 17.1, "Y"))
          self.assertAlmostEqual(row["past_m"], .88)
        else:
          self.assertIsNone(row["release_s"])
    for arm, effect in (("padding", "early"), ("settle", "late")):
      row = tp.replay(4., "later", "long", None, "ok", "lit", effect, arm, "unique")
      self.assertEqual((row["outcome"], row["cause"], row["color"]), ("overrun", "blank", "G"))
      self.assertAlmostEqual(row["past_m"], .88)


class TestPairingEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    def read(name):
      path = Path(__file__).resolve().parents[3] / f"docs/altis/research/turn_{name}.csv"
      with path.open(newline="") as f:
        return list(csv.DictReader(f))
    cls.rows = read("pairing")
    cls.old = [r for r in read("direction") if r["mode"] == "hold"]

  def test_grid_and_all_baselines(self):
    def key(r):
      return tuple(r[k] for k in ("v", "road", "scene", "offset", "fault", "view", "arm"))
    previous = {key(r): r for r in self.old}
    grid = set(product(("3.0", "4.0"), ("clean", "later"), tp.settings(), tp.ag.EXTRA, tp.METHODS))
    self.assertEqual(len(self.rows), 1248)
    self.assertEqual(len({key(r) for r in self.rows if r["method"] == "prior"}), 272)
    for row in self.rows:
      offset = float(row["offset"]) if row["offset"] else None
      case = row["scene"], offset, row["fault"], row["view"], row["effect"]
      grid.remove((row["v"], row["road"], case, row["arm"], row["method"]))
      self.assertFalse(row["contact_s"])
      if row["method"] == "prior":
        old = previous[key(row)]
        for column in old.keys() & row.keys():
          self.assertEqual(row[column], old[column])
      if row["outcome"] == "late":
        self.assertEqual(row["color"], "Y")
      if row["method"] != "prior" and row["view"] == "swap" and row["effect"] == "clear":
        self.assertEqual((row["notice"], row["release_s"]), ("wrong", ""))
    self.assertFalse(grid)

  def test_paired_failures_and_costs(self):
    for arm, method in product(tp.ag.EXTRA, tp.METHODS):
      rows = [r for r in self.rows if r["arm"] == arm and r["method"] == method]

      def outcomes(effect, view="lit", fault="ok", rows=rows):
        return Counter(r["outcome"] for r in rows if (r["effect"], r["view"], r["fault"]) == (effect, view, fault))

      self.assertEqual(outcomes("clear"), {"arrived": 8, "signal_help": 72})
      original = {"arrived": 16, "late": 8} if arm == "padding" else {"arrived": 4, "late": 16, "signal_help": 4}
      self.assertEqual(outcomes("clear", "swap", "alias"), original if method == "prior" else {"signal_help": 24})
      self.assertEqual(outcomes("echo", "swap", "alias"), {"signal_help": 24} if method == "unique" else original)
      self.assertEqual(outcomes("cross", "swap", "alias"), original)
      self.assertEqual(outcomes("clear", "lit", "alias"), {"signal_help": 4})
      short = {"late": 4, "signal_help": 16} if arm == "padding" and method != "unique" else {"signal_help": 20}
      self.assertEqual(outcomes("clear", "lit", "shared"), short)
      for effect in ("equal", "cover"):
        self.assertEqual(outcomes(effect), {"signal_help": 4} if method == "unique" else {"arrived": 4})
      cutoff = "early" if arm == "padding" else "late"
      self.assertEqual(outcomes(cutoff), {"arrived": 4} if method == "prior" else {"overrun": 3, "arrived": 1})
      self.assertEqual(outcomes("clear", "gap12" if arm == "padding" else "gap21")["overrun"], 0 if method == "unique" else 3)
