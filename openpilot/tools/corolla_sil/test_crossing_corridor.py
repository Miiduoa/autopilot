"""Independent study of off-station blindness, progressively wider vetoes and time truncation."""
from collections import Counter
from itertools import product
import unittest

import numpy as np

from openpilot.tools.corolla_sil import crossing_body as b, crossing_corridor as c, crossing_corridor_depth as depth
from openpilot.tools.corolla_sil import crossing_corridor_finish as finish, crossing_rays as rays
from openpilot.tools.corolla_sil.test_moving_replay_evidence import ROOT, read


class TestCorridor(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.main = read("crossing_corridor")
    cls.deep = read("crossing_corridor_depth")

  def test_partial_visibility_and_order(self):
    for z in (0., .6, 1.2, 1.8, 2.4, 3., 5.4):
      box = rays.Box(-5.1, -4.5, rays.DEPTH+z, rays.DEPTH+.6+z, 1.7)
      for x in (15.15059, 15.29745):
        single = b.observe(rays.Camera(), (box,), (box,), x)
        five = c.corridor((box,), x)
        eleven, extra = depth.proof((box,), x)
        self.assertTrue(extra <= eleven <= five <= single.long)
        if z <= 3.:
          self.assertLessEqual(eleven, 4.8+1e-8)
        if z > 1.8:
          self.assertGreater(five, 10.2)
        if z > 3.:
          self.assertGreater(eleven, 8.7)
    self.assertEqual(c.corridor(None, 15.3), 0.)
    self.assertEqual(depth.proof(None, 15.3), (0., 0.))

  def test_observation_independent_of_future_motion(self):
    for pos, tick in product(c.OFFSETS, c.STARTS[1:]):
      a, b0 = c.make(f"z{pos}_{tick}"), c.make(f"z{pos}_0")
      self.assertEqual(a.frames[:tick+1], b0.frames[:tick+1])
      self.assertNotEqual(a.frames[tick+1], b0.frames[tick+1])
      mask = a.scene.gt[:, 1] == 2
      np.testing.assert_array_equal(a.scene.gt[mask][:tick+1], b0.scene.gt[mask][:tick+1])

  def test_crossing_matrix(self):
    pairs = (("line", "buffer"), ("line", "tail"), ("line", "margin"), ("strip", "tail"), ("strip", "margin"))
    expected = set(product(("nominal", "slow"), ("2", "5"), c.cases(), pairs))
    self.assertEqual(len(self.main), 600)
    for r in self.main:
      expected.remove((r["plant"], r["delay"], r["scene"], (r["mode"], r["rule"])))
      if r["scene"].endswith("_0"):
        self.assertFalse(r["contact_s"])
      if r["scene"].startswith("z") and r["contact_s"]:
        entry = int(r["scene"].split("_")[1])/10.+2.4
        self.assertGreaterEqual(float(r["contact_s"])+1e-5, entry)
        if r["result"] == "L":
          self.assertAlmostEqual(float(r["contact_s"]), entry)
    self.assertFalse(expected)

  def test_earlier_and_new_contacts(self):
    for mode, rule, hit, passed in (("line", "buffer", 0, 24), ("line", "tail", 49, 20), ("line", "margin", 44, 20),
                                     ("strip", "tail", 22, 8), ("strip", "margin", 20, 8)):
      group = [r for r in self.main if r["mode"] == mode and r["rule"] == rule and r["scene"].startswith("z")]
      self.assertEqual(len(group), 96)
      self.assertEqual(sum(bool(r["contact_s"]) for r in group), hit)
      self.assertEqual(sum(r["result"] == "P" for r in group if r["scene"].endswith("_0")), passed)
      if mode == "strip":
        self.assertTrue(all(int(r["scene"][1:].split("_")[0]) >= 240 for r in group if r["contact_s"]))

  def test_missing_and_falsely_clear_are_different(self):
    for name, expected in (("missing", "S"), ("phantom", "F"), ("floor", "F"), ("visible", "S"), ("alone", "P")):
      group = [r for r in self.main if r["scene"] == name]
      self.assertEqual(Counter(r["result"] for r in group), {expected: 20})
    dropout = c.Sweep("missing", True).capture(70, 15.3)
    invisible = c.Sweep("phantom", True).capture(70, 15.3)
    self.assertEqual(dropout.long, 0.)
    self.assertGreater(invisible.long, 10.)

  def test_additional_sections(self):
    self.assertEqual(len(self.deep), 600)
    expected = set(product(("nominal", "slow"), ("2", "5"), (*c.cases(), *depth.EXTRA), ("long", "paced"), ("tail", "margin")))
    expected.update(product(("nominal", "slow"), ("2", "5"), depth.EXTRA, ("strip",), ("tail", "margin")))
    for r in self.deep:
      expected.remove(tuple(r[k] for k in ("plant", "delay", "scene", "mode", "rule")))
      if r["scene"].startswith("z") and r["scene"] not in depth.EXTRA:
        self.assertEqual(r["result"], "S")
      if r["mode"] == "paced" and r["rule"] == "margin":
        self.assertEqual(r["result"], "S")
      if r["support_m"]:
        self.assertGreater(float(r["support_m"]), b.required(r["rule"], int(r["delay"])))
    self.assertFalse(expected)

  def test_late_failure_preserved(self):
    late = [r for r in self.deep if r["result"] == "U"]
    extension = read("crossing_corridor_finish")
    self.assertEqual(len(late), 2)
    self.assertEqual(len(extension), 2)
    for old, row in zip(late, extension, strict=True):
      self.assertEqual(old["scene"], finish.NAME)
      self.assertEqual(old["mode"], row["mode"])
      self.assertFalse(old["contact_s"])
      self.assertEqual(old["release_s"], row["release_s"])
      t = [float(row[k]) for k in ("release_s", "last_line_s", "front_s", "stop_s", "restart_s", "contact_s")]
      self.assertEqual(t, sorted(t))
      self.assertLess(float(row["stop_m"]), float(row["x20_m"]))
      self.assertTrue(18. < float(row["x20_m"]) < 23.4)
      self.assertGreater(float(row["contact_s"]), 20.)
      self.assertEqual((row["type"], row["person"], row["impact_kph"]), ("front", "2", "15.50449"))
    self.assertTrue((ROOT/"crossing_corridor_depth.csv").is_file())
