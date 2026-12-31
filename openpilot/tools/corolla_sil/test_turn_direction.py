"""Pixel classification, crop timing and closed-loop false-withdrawal regressions."""
from collections import Counter
import csv
from itertools import product
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from openpilot.tools.corolla_sil import turn_agreement as ag
from openpilot.tools.corolla_sil import turn_direction as td


class TestDirection(unittest.TestCase):
  def setUp(self):
    blocked = self.enterContext(patch("requests.sessions.Session.request", side_effect=AssertionError("No network")))
    self.addCleanup(blocked.assert_not_called)

  def test_pixels_and_heading_order(self):
    for stamp, reverse in product((145, 148, 151, 154), (True, False)):
      for fault, view, expected in (("ok", "lit", "left"), ("alias", "lit", "up"), ("alias", "swap", "left"),
                                    ("ok", "none", "dark"), ("ok", "double", "unclear")):
        base = ag.observe(stamp, 41., 14.25, 20.25, fault)
        frame = td.image(base, 41., 14.25, reverse, view)
        self.assertEqual(frame.lamps, base.lamps)
        self.assertEqual(td.inspect(frame, 48.)[0], expected)
        shuffled = td.View(stamp, frame.lamps[::-1], frame.pixels, frame.centers[::-1])
        self.assertEqual(td.inspect(frame, 48.), td.inspect(shuffled, 48.))
        self.assertEqual(td.inspect(frame, 40.), ("unclear", -1))
    # Reject a horizontal arrow pointing the other way.
    source = np.frombuffer(td.render(1, True, "lit"), np.uint8).reshape(td.SHAPE)
    self.assertEqual(td.direction(source[:, ::-1].tobytes(), 70), "unclear")
    with self.assertRaises(ValueError):
      td.direction(b"", 12)

  def test_pixels_remain_independent_of_semantic_tags(self):
    for reverse in (False, True):
      good = td.image(ag.observe(145, 41., 14.25, 20.25, "ok"), 41., 14.25, reverse, "lit")
      alias = td.image(ag.observe(145, 41., 14.25, 20.25, "alias"), 41., 14.25, reverse, "lit")
      self.assertEqual(good.pixels, alias.pixels)
      self.assertNotEqual(td.inspect(good, 48.)[0], td.inspect(alias, 48.)[0])
      self.assertEqual(good.centers[0], alias.centers[0])
      self.assertNotEqual(good.lamps[0].direction, alias.lamps[0].direction)

  def test_hold_is_measured_from_actual_capture(self):
    def frame(stamp, view):
      return td.image(ag.observe(stamp, 41., 14.25, 20.25, "ok"), 41., 14.25, False, view)
    for mode in ("pair", "hold"):
      gate = td.Check(4., lambda t, d: None, lambda t, d: 84., "padding", mode)
      gate.frames.extend((frame(154, "lit"), frame(157, "lit")))
      self.assertEqual(gate.assess(158, 48., True), "invalid")
      self.assertEqual(gate.assess(159, 48., True), "left")
      gate.frames.append(frame(160, "none"))
      for tick in range(162, 165):
        self.assertEqual(gate.assess(tick, 48., False), "dark" if mode == "pair" else "hold")
      self.assertEqual(gate.confirmed, 157)
      gate.frames.append(frame(163, "none"))
      self.assertEqual(gate.assess(165, 48., False), "dark")
      self.assertEqual(gate.assess(165, 48., True), "dark")
      gate.frames.append(frame(166, "swap"))
      self.assertEqual(gate.assess(168, 48., False), "up" if mode == "pair" else "jump")

  def test_short_green_and_wrong_crop(self):
    for scene in ("cut250", "cut325"):
      old, pair, hold = (td.replay(4., "later", scene, None, "alias", "lit", "settle", m) for m in td.MODES)
      self.assertEqual(old["outcome"], "late")
      for veto in (pair, hold):
        self.assertEqual((veto["outcome"], veto["notice"], veto["release_s"]), ("signal_help", "up", None))
      wrong = td.replay(4., "later", scene, None, "alias", "swap", "settle", "hold")
      for key in ("outcome", "release_s", "withdraw_s", "entry_s", "past_m"):
        self.assertEqual(wrong[key], old[key])
      if scene == "cut250":
        self.assertAlmostEqual(wrong["past_m"], .88)

  def test_additive_checks_and_failures(self):
    for parent, view in (("padding", "one"), ("settle", "late")):
      prior, pair, hold = (td.replay(4., "later", "long", None, "ok", view, parent, m) for m in td.MODES)
      self.assertEqual((prior["outcome"], pair["outcome"], hold["outcome"]), ("arrived", "overrun", "arrived"))
      self.assertAlmostEqual(pair["past_m"], .88)
      self.assertEqual(hold["entry_s"], prior["entry_s"])
    for fault in ("ghost", "blink"):
      original = ag.replay(4., "later", "long", None, fault, "padding")
      for mode in td.MODES:
        row = td.replay(4., "later", "long", None, fault, "lit", "padding", mode)
        for key in ("outcome", "withdraw_s", "entry_s", "cause", "past_m"):
          self.assertEqual(row[key], original[key])


class TestDirectionEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    def read(name):
      path = Path(__file__).resolve().parents[3] / f"docs/altis/research/turn_{name}.csv"
      with path.open(newline="") as f:
        return list(csv.DictReader(f))
    cls.rows = read("direction")
    cls.old = read("agreement_extra")

  def test_previous_denials_preserved(self):
    self.assertEqual(len(self.rows), 1368)
    grid = set(product(("3.0", "4.0"), ("clean", "later"), td.settings(), ag.EXTRA, td.MODES))
    prior = Counter()
    for r in self.rows:
      offset = float(r["offset"]) if r["offset"] else None
      grid.remove((r["v"], r["road"], (r["scene"], offset, r["fault"], r["view"]), r["arm"], r["mode"]))
      self.assertFalse(r["contact_s"])
      if r["mode"] == "prior" and r["view"] == "lit":
        key = (r["scene"], r["fault"], r["arm"], "car" if r["offset"] else "empty")
        prior[key, "n"] += 1
        prior[key, r["outcome"]] += 1
        prior[key, "released"] += bool(r["release_s"])
    self.assertFalse(grid)
    n = 0
    for r in self.old:
      key = tuple(r[k] for k in ("scene", "fault", "arm", "traffic"))
      if prior[key, "n"]:
        for field in ("n", "released", "arrived", "late", "overrun", "signal_help", "contact"):
          self.assertEqual(prior[key, field], int(r[field]))
        n += int(r["n"])
    self.assertEqual(n, 296)

  def test_rejection_cost_and_common_failures(self):
    for arm in ag.EXTRA:
      rows = [r for r in self.rows if r["arm"] == arm]
      for prior, pair, hold in zip(rows[::3], rows[1::3], rows[2::3], strict=True):
        if prior["view"] == "swap" or (prior["view"] == "lit" and prior["fault"] != "alias"):
          for key in ("outcome", "release_s", "entry_s", "withdraw_s", "cause", "past_m"):
            self.assertEqual(prior[key], pair[key])
            self.assertEqual(prior[key], hold[key])
      aliases = [r for r in rows if r["fault"] == "alias" and r["view"] == "lit"]
      expected = {"arrived": 16, "signal_help": 16, "late": 8} if arm == "padding" else {"arrived": 4, "signal_help": 20, "late": 16}
      self.assertEqual(Counter(r["outcome"] for r in aliases if r["mode"] == "prior"), expected)
      self.assertTrue(all(r["outcome"] == "signal_help" and not r["release_s"] for r in aliases if r["mode"] != "prior"))

  def test_gaps_move_the_failures(self):
    self.enterContext(patch("requests.sessions.Session.request", side_effect=AssertionError("Unexpected network")))
    for arm, pair_bad, hold_bad in (("padding", "gap15", "gap12"), ("settle", "gap24", "gap21")):
      for mode, expected in (("pair", pair_bad), ("hold", hold_bad)):
        rows = [r for r in self.rows if r["arm"] == arm and r["view"] in td.GAPS and r["mode"] == mode]
        self.assertEqual(len(rows), 28)
        self.assertEqual([r["view"] for r in rows if r["outcome"] == "overrun"], [expected] * 3)
    pair, hold = (td.replay(4., "later", "long", None, "ok", "gap12", "padding", m) for m in ("pair", "hold"))
    self.assertEqual((pair["withdraw_s"], pair["release_s"], pair["outcome"]), (15.9, 17.7, "arrived"))
    self.assertAlmostEqual(pair["margin_m"], .38)
    self.assertEqual((hold["notice_s"], hold["withdraw_s"], hold["outcome"]), (15.9, 16.2, "overrun"))
    self.assertAlmostEqual(hold["past_m"], .88)
