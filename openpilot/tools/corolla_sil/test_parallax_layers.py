"""Synthetic boundaries, no-lookahead checks and regressions on the compact layer audit."""
from collections import Counter
import unittest

import numpy as np

from openpilot.tools.corolla_sil import parallax_layers as pl, parallax_layers_gate as gate, parallax_station_broad as prior, pixel_depth as pd
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


def blank(n):
  return {k: [pl.EMPTY]*n for k in pl.LABELS}, np.repeat(np.eye(4)[None], n, axis=0), np.arange(n)


class TestLayers(unittest.TestCase):
  def test_codes(self):
    self.assertEqual(len(set(pl.ALPHABET)), len(pd.Z))
    for i, z in enumerate(pd.Z):
      self.assertEqual(pl.decode(pl.encode(i)), z-.5)
    self.assertIsNone(pl.decode(pl.encode(None)))
    for bad in ("", "ab", " ", ","):
      with self.assertRaises(ValueError):
        pl.decode(bad)
    with self.assertRaises(ValueError):
      pl.encode(len(pd.Z))

  def test_integral_image_matches_existing_geometry(self):
    rng = np.random.default_rng(41)
    x, y, z = rng.uniform([-3., -.3, 2.], [3., 2., 22.], (30000, 3)).T
    actual = pl.areas(x, y, z, 129000.)
    ref = pd.support(x, y, z, 129000., radius=pl.RADIUS)
    np.testing.assert_array_equal(actual.min(axis=0), ref)

  def test_band_and_depth_boundaries(self):
    y = np.array([-.15, .25, .65, 1.05])
    x = np.zeros(4)
    z = np.full(4, 2.5)
    areas = pl.areas(x, y, z, 100.)
    np.testing.assert_array_equal(areas[:, pl.RADIUS, 0], [.0625]*3)
    self.assertEqual(pl.decode(pl.extract(areas, areas, 250)["face"]), 2.5)
    self.assertFalse(pl.areas(x, y, z+18., 100.).any())
    with self.assertRaises(ValueError):
      pl.extract(areas, areas, 258)

  def test_adjacent_reverse_and_flank(self):
    a = np.zeros((3, pl.RADIUS*2+1, len(pd.Z)))
    a[[0, 2], pl.RADIUS, 0] = .1  # no middle layer
    a[:2, pl.RADIUS, 1] = pd.MIN_AREA
    a[1:, pl.RADIUS-12, 6] = pd.MIN_AREA
    a[:, pl.RADIUS+12, 10] = pd.MIN_AREA
    a[:2, 0, 2] = pd.MIN_AREA
    b = a.copy()
    b[0, pl.RADIUS, 1] = 0.
    values = {k: pl.decode(v) for k, v in pl.extract(a, b, 275).items()}
    self.assertEqual(values, {"face": 5., "broad": 2.75, "upper": 2.75, "lower": 4.,
                              "upper_lr": 5., "lower_lr": 4., "flank_lr": 3.})
    a[:] = 0.
    a[:, 0, 20] = .04  # Z centre exactly 8.0 m, outside the additional flank band
    self.assertEqual(pl.extract(a, a, 0)["flank_lr"], pl.EMPTY)
    with self.assertRaises(ValueError):
      pl.extract(a, a+.01, 0)

  def test_reverse_subpixel_tolerance(self):
    raw = np.full((2, 30), 112, np.int16)
    mirror = raw.copy()
    raw[:, 20] = 145
    mirror[0, 11], mirror[1, 11] = 161, 162
    _, _, agree = pl.consistency.agree(raw, mirror)
    self.assertEqual(agree.tolist(), [True, False])

  def test_confirmation_order_and_expiry(self):
    signal, poses, stamps = blank(12)
    signal["face"][1] = pl.encode(36)
    signal["flank_lr"][1:] = [pl.encode(10)]*11
    signal["broad"][1:] = [pl.encode(6)]*11
    out = {t: (i, lines) for t, i, lines in gate.candidates(signal, poses, stamps, 2)}
    self.assertEqual(out[3][1]["face"], 10.)
    self.assertEqual(out[3][1]["steady"], 10.)
    self.assertEqual(out[4][1]["steady"], 3.5)
    self.assertEqual(out[8][1]["gated"], 3.5)
    self.assertIsNone(out[9][1]["gated"])
    self.assertIsNone(out[9][1]["linked"])
    signal["flank_lr"][3] = pl.encode(14)
    self.assertIsNone(list(gate.candidates(signal, poses, stamps, 2))[2][2]["steady"])  # exactly 1 m apart
    stamps[3] = -1
    stamps[4:] -= 1
    signal["flank_lr"][3] = pl.encode(10)
    dropped = {t: c for t, i, c in gate.candidates(signal, poses, stamps, 2)}
    self.assertNotIn(5, dropped)
    self.assertIsNone(dropped[6]["steady"])
    self.assertEqual(dropped[7]["steady"], 3.5)

  def test_static_transfer_and_future_independence(self):
    signal, poses, stamps = blank(15)
    signal["face"][2] = pl.encode(20)
    signal["flank_lr"][2] = pl.encode(10)
    poses[7, 2, 3] = 1.
    first = list(gate.candidates(signal, poses, stamps, 5))
    self.assertEqual(first[1][2]["face"], 5.)
    self.assertEqual(first[1][2]["flank"], 2.5)
    signal["face"][3:] = [pl.encode(5)]*12
    poses[8:, 2, 3] = 3.
    self.assertEqual(first[:2], list(gate.candidates(signal, poses, stamps, 5))[:2])
    stamps[4] = 3
    with self.assertRaises(ValueError):
      list(gate.candidates(signal, poses, stamps, 5))


def table(name):
  return read("parallax_layers_"+name)


class TestLayerEvidence(unittest.TestCase):
  def test_images(self):
    prior_rows = read("parallax_station_source")
    expected = {r["seq"]: int(r["frames"])+1 for r in prior_rows}
    signal = table("signals")
    self.assertEqual({r["seq"]: int(r["frames"]) for r in signal}, expected)
    self.assertEqual(sum(int(r["matched"]) for r in signal), 2649)
    self.assertEqual(sum(int(r["frames"]) for r in signal), 2726)
    for row in signal:
      self.assertTrue(0 < int(row["agreed"]) < int(row["pixels"]))
      for k in pl.LABELS:
        self.assertEqual(len(row[k]), int(row["frames"]))
      for codes in zip(*(row[k] for k in pl.LABELS), strict=True):
        face, _, top, low, checked_top, checked_low, flank = [pl.decode(c) for c in codes]
        if face is not None:
          self.assertLessEqual(max(top, low), face)
        for original, checked in ((top, checked_top), (low, checked_low)):
          if checked is not None:
            self.assertLessEqual(original, checked)
            if checked < 7.5:
              self.assertLessEqual(flank, checked)
        if flank is not None:
          self.assertLess(flank, 7.5)
    detail = table("detail")
    self.assertEqual(len(detail), 42)
    source, = [r for r in signal if r["seq"] == "19"]
    for r in detail:
      for k in pl.LABELS:
        self.assertEqual(float(r[k]) if r[k] else None, pl.decode(source[k][int(r["t"])]))
      self.assertLessEqual(float(r["lr_triple"]), float(r["raw_triple"])+.000002)

  def test_summary(self):
    rows = table("summary")
    self.assertEqual(len({(r["delay"], r["group"], r["method"]) for r in rows}), 3*4*len(gate.METHODS))
    old = {(r["delay"], r["group"], r["method"]): r for r in read("parallax_station_broad") if r["method"] in ("face", "linked")}
    for r in rows:
      self.assertEqual(int(r["positive"]), sum(int(r[k]) for k in ("missing", "early", "within", "late")))
      self.assertLessEqual(int(r["late3_ids"]), int(r["late3"]))
      self.assertLessEqual(int(r["late3"]), int(r["late"]))
      self.assertLessEqual(int(r["extras"]), int(r["clear"]))
      self.assertLessEqual(int(r["extras_history"]), int(r["extras"]))
      key = r["delay"], r["group"], r["method"]
      if key in old:
        expected = old.pop(key)
        for k in expected.keys() & r.keys():
          self.assertEqual(expected[k], r[k], (key, k))
    self.assertFalse(old)

  def test_linked_reversals(self):
    rows = {(r["delay"], r["method"]): r for r in table("summary") if r["group"] == "all"}
    states = ("missing", "early", "within", "late")
    pairs = table("paired")
    self.assertEqual(len(pairs), 3*len(gate.METHODS))
    for r in pairs:
      current, ref = rows[r["delay"], r["method"]], rows[r["delay"], "linked"]
      for name in states:
        self.assertEqual(int(ref[name]), sum(int(r[name+"_"+k]) for k in states))
        self.assertEqual(int(current[name]), sum(int(r[k+"_"+name]) for k in states))
      self.assertEqual(int(ref["extras"])+int(r["added"])-int(r["removed"]), int(current["extras"]))

  def test_examples_and_chronology(self):
    old = {(r["t"], r["delay"]): r for r in read("parallax_station_examples")}
    current = table("examples")
    for r in current:
      self.assertIn(int(r["t"])-int(r["capture"])-int(r["delay"]), (0, 1))
      for k in gate.METHODS:
        if r["face"]:
          self.assertLessEqual(float(r[k]), float(r["face"]))
      self.assertEqual(r["gated"], r["flank"] if r["gated"] else "")
      if r["id"] in ("83", "56"):
        ref = old.pop((r["t"], r["delay"]))
        for k in ("seq", "id", "target", "face", "linked", "capture"):
          self.assertEqual(r[k], ref[k])
    self.assertFalse(old)
    status = Counter(prior.category(float(r["face"]) if r["face"] else None, float(r["target"]))
                     for r in current if r["delay"] == "5" and r["id"] == "83")
    self.assertEqual(status, {"missing": 3, "late": 12, "within": 1})

  def test_extremes(self):
    rows = {(int(r["delay"]), r["case"]): r for r in table("extremes")}
    self.assertEqual(len(rows), 9)
    for d in (0, 2, 5):
      low, high, reg = [rows[d, key] for key in ("nearest", "farthest", "regression")]
      self.assertLessEqual(float(low["gated"])-float(low["target"]), float(reg["gated"])-float(reg["target"]))
      self.assertLess(float(reg["gated"])-float(reg["target"]), -.75)
      self.assertLessEqual(abs(float(reg["linked"])-float(reg["target"])), .75)
      self.assertEqual(float(high["gated"])-float(high["target"]) > 3., d == 5)
      for row in (low, high, reg):
        self.assertIn(int(row["t"])-int(row["capture"])-d, (0, 1))
        self.assertEqual(row["gated"], row["flank"])

  def test_arrivals(self):
    direct = {(r["seq"], r["id"]): r for r in read("parallax_side_entries")}
    rows = table("arrivals")
    self.assertEqual(len(rows), 36)
    for r in rows:
      anchor = direct[r["seq"], r["id"]]
      self.assertEqual((r["start"], r["end"]), (anchor["enter"], anchor["mid_end"]))
      for k in gate.METHODS:
        self.assertEqual(len(r[k]), int(r["end"])-int(r["start"])+1)
        self.assertTrue(set(r[k]) <= set("-omelwx"))
        self.assertEqual([c in "-o" for c in r[k]], [c in "-o" for c in r["face"]])
    for r in table("examples"):
      info, = [v for v in rows if (r["seq"], r["id"], r["delay"]) == (v["seq"], v["id"], v["delay"])]
      for k in gate.METHODS:
        gap = float(r["target"])
        v = None if not r[k] else float(r[k])
        code = "x" if v is not None and v-gap > 3. else prior.category(v, gap)[0]
        self.assertEqual(info[k][int(r["t"])-int(info["start"])], code)
