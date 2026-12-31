"""Preserve both the new side hit and the alternate reconstruction."""
from types import SimpleNamespace
import unittest

import numpy as np

from openpilot.tools.corolla_sil import crossing_counterexample as toggle
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


class TestReportToggle(unittest.TestCase):
  def test_only_one_box_at_one_receipt(self):
    base = ((), (2.,), (5.,))
    extended = ((), (2., 2.), (4., 5., 6.))
    confirmed = ((), (2.,), (5., 6.))
    index, depth, variants = toggle.flip(base, extended, confirmed)
    self.assertEqual((index, depth), (1, 2.))
    self.assertEqual(len(variants), 6)
    for name, source in (("original", base), ("extended", extended), ("confirmed", confirmed)):
      for enabled in (False, True):
        self.assertEqual(variants[name, enabled], (source[0], extended[1] if enabled else base[1], source[2]))
    for other, supported in ((base, base), (extended, extended), (((), (1., 2., 3.), (5.,)), base), (base[:-1], base)):
      with self.assertRaises(ValueError):
        toggle.flip(base, other, supported)

  def test_skip_missing_pedestrian_frames(self):
    gt = np.zeros((2, 11))
    gt[:, 0] = [1, 2]
    gt[:, 6] = [-1.3, -1.1]
    gt[:, 8] = [8., 9.]
    car = SimpleNamespace(t=np.arange(21)/100., cols={"x": np.arange(21)*.1})
    self.assertAlmostEqual(toggle.at_entry(gt, 0, .15, car)["relative_z_m"], 5.5)
    with self.assertRaises(ValueError):
      toggle.at_entry(gt, 0, .18, car)
    gt[-1, 0] = 3
    with self.assertRaises(ValueError):
      toggle.at_entry(gt, 0, .15, car)

  def test_reconstruction_identifies_different_pedestrians(self):
    rows = read("crossing_counterexample")
    self.assertEqual(len(rows), 6)
    for r in rows:
      self.assertEqual((r["capture"], r["track"], r["person"], r["receipt_s"]), ("34", "2", "-1", "0.6"))
      enabled = r["include_first"] == "True"
      self.assertEqual((r["wait_s"], r["decel_s"]), ("0.6", "1.07") if enabled else ("0.7", "1.16"))
      self.assertEqual(r["contact_type"], "side" if enabled else "")
      self.assertEqual(r["contact_id"], "8" if enabled else "")
      self.assertEqual(r["gps_contact_id"], "8" if enabled else "7")
      self.assertEqual(r["gps_contact_type"], "side")
      self.assertEqual(-4.93 <= float(r["relative_z_m"]) <= .30, enabled)
      self.assertAlmostEqual(float(r["person_z_m"]) - float(r["front_m"]), float(r["relative_z_m"]), places=4)
    for off, on in zip(rows[::2], rows[1::2], strict=True):
      self.assertEqual((off["rest"], off["include_first"], on["include_first"]), (on["rest"], "False", "True"))
      self.assertAlmostEqual(float(off["front_m"]) - float(on["front_m"]), 2.26611, places=4)

  def test_same_outputs_as_corresponding_full_replays(self):
    cases = {(r["rest"], r["include_first"]): r for r in read("crossing_counterexample")}
    for table, replacement in (("crossing_replay", ("extended", "True")), ("crossing_checked", ("confirmed", "False"))):
      pair = [r for r in read(table) if r["run"] == "111"]
      for result, expected in zip(pair, (cases["original", "False"], cases[replacement]), strict=True):
        for key in ("contact_s", "contact_id", "impact_kph", "gps_contact_s", "gps_impact_kph", "wait_s", "plan_s", "pcm_s", "decel_s"):
          self.assertEqual(result[key], expected[key])
