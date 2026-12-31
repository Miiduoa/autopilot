"""Matched stop-only replays, including the failures and deliberately removed warning packets."""
from itertools import product
import unittest
from xml.etree import ElementTree

import numpy as np

from openpilot.tools.corolla_sil import parallax_bridge as pb, parallax_loss, parallax_motion as pm, parallax_plot
from openpilot.tools.corolla_sil import parallax_replay as replay, pixel_horizon, pixel_replay as pr
from openpilot.tools.corolla_sil.test_moving_replay_evidence import ROOT, read
from openpilot.tools.corolla_sil.test_parallax_motion import grid, translated


class TestParallaxReplay(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.rows = read("parallax_replay")
    cls.table = {(r["run"], r["fault"], r["mode"]): r for r in cls.rows}
    cls.bridge = read("parallax_bridge")
    cls.loss = read("parallax_loss")
    cls.timeline = read("parallax_timeline")

  def test_wide_adds_but_cannot_replace(self):
    tracker = pm.Tracker()
    for x in (2.4, 2.3, 2.2, 2.1):
      frame = grid(-1., x, 5.4)
      current, projected = replay.clouds(frame, translated(-.1), tracker, 2.)
      prior = pr.points(frame[replay.pg.MIDDLE], translated(-.1), True)
      self.assertEqual(len(current), 3)
      np.testing.assert_allclose(prior, current[:1])
    np.testing.assert_allclose(projected, [[1.2, 5.]])
    self.assertTrue(pr.seen(projected, 3.49, True))
    self.assertFalse(pr.seen(projected, 3.5, True))
    _, lost = replay.clouds(grid(), np.eye(4), tracker, 2.)
    self.assertEqual(lost.shape, (0, 2))

  def test_no_new_anchor(self):
    state = pr.Retain(10)
    self.assertEqual(state.step(0, 1., (2.,), False), (2.,))
    self.assertEqual(state.step(1, 1., (), False), ())
    self.assertEqual(state.step(2, 1., (), True), ())
    self.assertEqual(state.step(3, 1., (2.,), False), (2.,))
    self.assertEqual(state.step(4, 1., (), True), (2.,))
    self.assertEqual(state.step(5, 1.0001, (), False), ())

  def test_design_and_baselines(self):
    self.assertEqual(len(self.rows), 96)
    self.assertEqual(set(self.table), set(product(pr.view_restart.STOPS, pr.FAULTS, replay.MODES)))
    for previous in read("pixel_replay"):
      if previous["mode"] == "one":
        row = self.table[previous["run"], previous["fault"], "one"]
        for key in previous.keys()-{"shared_s", "changed_s"}:
          self.assertEqual(row[key], previous[key])
        self.assertFalse(row["changed_s"])

  def test_horizon_and_consistency(self):
    for row in self.rows:
      prior = self.table[row["run"], row["fault"], "one"]
      self.assertEqual(row["stop_s"], prior["stop_s"])
      self.assertEqual(float(row["shared_s"]), min(float(r["until_s"]) for r in (row, prior)))
      if row["changed_s"]:
        self.assertLessEqual(float(row["changed_s"]), float(row["shared_s"]))
      contacts = [float(row[k]) for k in ("contact_s", "gps_contact_s") if row[k]]
      if contacts:
        self.assertEqual(float(row["until_s"]), min(contacts))
      if row["rear_s"]:
        self.assertLess(float(row["rear_s"]), float(row["stop_s"]))
      if row["fault"] == "clear":
        self.assertFalse(contacts)
      if row["launch_s"]:
        self.assertLessEqual(float(row["launch_s"]), float(row["until_s"]))

  def test_tradeoffs(self):
    for name, expected in zip(replay.MODES, [(10, 1, 5), (10, 1, 5), (9, 0, 5), (9, 0, 5), (9, 0, 5),
                                             (8, 0, 4), (9, 2, 3), (11, 4, 4)], strict=True):
      group = [r for r in self.rows if r["mode"] == name]
      self.assertEqual((sum(bool(r["launch_s"]) for r in group),
                        sum(any(int(r[k]) for k in ("occupied", "gps_occupied")) for r in group),
                        sum(bool(r["contact_s"] or r["gps_contact_s"]) for r in group)), expected)
      self.assertEqual(sum(bool(r["rear_s"]) for r in group), 3)
    self.assertEqual(self.table["96", "unmarked", "black"]["impact_kph"], "19.40879")
    self.assertEqual(self.table["107", "unmarked", "long"]["impact_kph"], "13.65257")
    self.assertEqual(self.table["84", "unmarked", "approach"]["impact_kph"], "15.21652")
    self.assertEqual(self.table["84", "clear", "approach"]["launch_s"], "10.45")

  def test_extended_windows(self):
    rows = read("parallax_horizon")
    keys = {(r["run"], r["fault"], r["mode"]) for r in rows}
    self.assertEqual(len(rows), 16)
    self.assertEqual(keys, set(product(pixel_horizon.RUNS, pixel_horizon.FAULTS, replay.EXTEND)))
    for row in rows:
      ref = self.table[row["run"], row["fault"], row["mode"]]
      for key in row:
        if key.startswith("old_"):
          self.assertEqual(row[key], ref[key[4:]])
      for col in ("contact_s", "gps_contact_s", "impact_kph", "gps_impact_kph"):
        self.assertEqual(row[col], ref[col])
    self.assertEqual(sum(not r["old_launch_s"] and bool(r["launch_s"]) for r in rows), 3)
    self.assertEqual(sum(r["run"] == "96" and r["until_s"] == "21.0" and not r["launch_s"] for r in rows), 7)

  def test_retention_factorial(self):
    index = {(r["run"], r["fault"], round(float(r["keep_s"])*10), r["mode"]): r for r in self.bridge}
    self.assertEqual(len(self.bridge), 27)
    self.assertEqual(set(index), {(*pair, keep, method) for pair, keep, method in product(pb.RUNS, pb.KEEPS, pb.METHODS)})
    for row in self.bridge:
      self.assertFalse(row["contact_s"] or row["gps_contact_s"])
      if row["fault"] == "unmarked":
        if row["mode"] == "wide" or (row["mode"] == "approach" and row["keep_s"] == "2.0"):
          self.assertTrue(row["launch_s"])
          self.assertIn("83", (row["at_launch"], row["gps_at_launch"]))
        else:
          self.assertFalse(row["launch_s"])
          self.assertEqual(float(row["travel_m"]), 0.)
      else:
        self.assertEqual(row["launch_s"], {"2.0": "10.73", "2.5": "11.21", "3.0": "11.72"}[row["keep_s"]])

  def test_reception_trace(self):
    rows = self.timeline
    ref = self.table["107", "unmarked", "long"]
    self.assertEqual(len(rows), 118)
    self.assertEqual(sum(int(s["alert"]) for s in rows), int(ref["positive"]))
    for t, row in enumerate(rows, 30):
      self.assertEqual(t, round(10*float(row["received_s"])))
      self.assertEqual(t, int(row["frame"])-900+5)
      if row["retained"] == "1":
        self.assertEqual(float(row["speed"]), 0.)
    self.assertEqual([int(r["frame"]) for r in rows if r["people3"] == "83"], list(range(1009, 1016)))
    self.assertEqual([int(r["frame"]) for r in rows if r["people2"] == "83"], [1015])
    self.assertEqual([r["received_s"] for r in rows if r["id83"] == "113"], ["12.5"])
    self.assertEqual([r["tracks3"] for r in rows if r["received_s"] == "13.7" and r["people3"] == "-"], ["118"])
    self.assertEqual(max(float(r["received_s"]) for r in rows if int(r["retained"])), 10.6)

  def test_retrospective_prediction_loss(self):
    data = {(r["keep_s"], r["omit"]): r for r in self.loss}
    self.assertEqual(len(self.loss), 8)
    self.assertEqual(set(data), set(product(("2.0", "2.5"), parallax_loss.LOSS)))
    for k in ("2.0", "2.5"):
      ref, = [r for r in self.bridge if r["run"] == "107" and r["keep_s"] == k and r["fault"] == "unmarked" and r["mode"] == "long"]
      for omit, removed in parallax_loss.LOSS.items():
        row = data[k, omit]
        self.assertEqual(int(ref["positive"])-int(row["positive"]), len(removed))
        self.assertFalse(row["contact_s"] or row["gps_contact_s"])
        if omit == "all":
          for key in ref.keys() & row.keys()-{"shared_s", "changed_s"}:
            self.assertEqual(row[key], ref[key])
      self.assertEqual(data[k, "first"]["launch_s"], data[k, "both"]["launch_s"])
      self.assertEqual(data[k, "first"]["gps_at_launch"], "83")
    self.assertEqual(data["2.0", "last"]["launch_s"], "15.32")
    self.assertEqual(data["2.0", "last"]["travel_m"], "0.02691")
    self.assertFalse(data["2.5", "last"]["launch_s"])

  def test_plot_is_derived_from_rows(self):
    svg = parallax_plot.render(self.timeline, self.loss)
    self.assertEqual(svg, (ROOT/"parallax_launch.svg").read_text(encoding="utf-8"))
    self.assertIn("15.32", svg)
    self.assertIn("0.027", svg)
    self.assertEqual(ElementTree.fromstring(svg).attrib["role"], "img")
