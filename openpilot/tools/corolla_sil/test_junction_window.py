"""Test the spatial contact calculation and the published first-phase measurements."""
from dataclasses import replace
import unittest

import numpy as np

from openpilot.tools.corolla_sil import junction_window_score as ws
from openpilot.tools.corolla_sil.test_junction_evidence import load

METHODS = ("pace", "continue")
KEY = ("onset_ms", "plant", "method")


class TestContactBands(unittest.TestCase):
  def test_first_arrival_at_green_vs_stopped_on_line(self):
    t = np.arange(1001)*.01
    # The same endpoint x(10) and width can hide different 36 m grades.
    for speed, first, expected in ((3.6, 8.90, False), (4., 8., True)):
      x = np.tile(np.minimum(speed*t, 36.), (2, 1))
      v = np.where(x < 36., speed, 0.)
      summary, rows = ws.score(t, x, v, first, 3000, "nominal")
      self.assertEqual(summary[0]["red_width_m"], 4.)
      self.assertEqual(rows[-1]["crossing_s"], 36./speed)
      self.assertEqual(rows[-1]["before_green"], expected)

  def test_edges_and_incomplete_paths(self):
    t = np.array([0., 10.])
    actor = ws.ACTORS[0]
    lower, upper = ws.contact_bands(t, 7*t, actor)
    # A person centered at 4 s overlaps laterally between t=3 and 5.
    index = ws.CENTERS.index(4.)
    self.assertEqual(lower[index], 32.)
    self.assertAlmostEqual(upper[index], 35.-1.2)
    self.assertAlmostEqual(lower[ws.CENTERS.index(6.75)], 7*5.75-1.8-4.63)
    # Tangency counts for an anchor but has zero length in line space.
    lower, upper = ws.contact_bands(t, np.full_like(t, 33.2), actor)
    np.testing.assert_array_equal(lower, upper)
    for times, positions, chosen in ((t, -t, actor), (t/2, t, actor), (t, t, replace(actor, station=43.))):
      with self.assertRaises(ValueError):
        ws.contact_bands(times, positions, chosen)

  def test_stationary_and_moving_contacts_against_time_domain(self):
    t = np.arange(1001)*.01
    x = np.minimum(7*t, 35.)
    v = np.where(t < 5., 7., 0.)
    # Compare continuous widths with an independent 1 cm midpoint grid.
    for actor in ws.ACTORS:
      bands = ws.contact_bands(t, x, actor)
      values = ws.widths(t, x, v, actor, bands, ws.contact_bands(t, 7*t, actor))
      counts = np.zeros(4)
      for line in ws.LOW + (.5 + np.arange(400)) * .01:
        sample = replace(actor, station=line + (actor.station-ws.junction.LINE))
        stats, now = ws.junction_margin.hits(t, x, v, sample)
        _, old = ws.junction_margin.hits(t, 7*t, np.full_like(t, 7.), sample)
        counts += [len(now), stats["stationary_contacts"], len(now-old), len(old-now)]
      for k, width in zip(("hits", "stopped", "added", "removed"), counts*.01/len(ws.CENTERS), strict=True):
        self.assertAlmostEqual(values[f"{actor.name}_{k}_mean_m"], width, delta=.01)


class TestWindowEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.traces = load("junction_window", KEY)
    cls.lines = load("junction_window_lines", (*KEY, "line_m"))

  def test_paired_grid_and_refinement(self):
    expected = set()
    for plant in ws.junction.PLANTS:
      prior = None
      for ms in ws.GRID:
        current = self.lines[str(ms), plant, "continue", "36.0"]["before_green"]
        expected.update((str(ms), plant, m) for m in METHODS)
        if prior is not None and current != prior:
          expected.update((str(ms-50), plant, m) for m in METHODS)
        prior = current
    self.assertEqual(set(self.traces), expected)
    self.assertEqual(set(self.lines), {(*key, str(s)) for key in expected for s in ws.STATIONS})
    for key, r in self.traces.items():
      self.assertEqual(r["grid"], str(int(key[0]) in ws.GRID))
      x = float(r["x_at_10_m"])
      self.assertAlmostEqual(float(r["red_width_m"]), min(4., max(0., x-32.)))
      for station in ws.STATIONS:
        a = self.lines[*key, str(station)]
        for field in r.keys() & a.keys():
          self.assertEqual(r[field], a[field])
        self.assertEqual(a["before_green"], str(bool(a["crossing_s"]) and float(a["crossing_s"]) < ws.RED_END))
        if abs(station-x) > 1e-5:
          self.assertEqual(a["before_green"], str(station < x))
        baseline = self.lines[key[0], key[1], "pace", str(station)]
        self.assertEqual(a["observed_crossing_s"], baseline["observed_crossing_s"])
        for actor in ws.ACTORS:
          k = actor.name + "_"
          self.assertTrue(0 <= int(a[k+"stopped"]) <= int(a[k+"hits"]) <= len(ws.CENTERS))
          self.assertEqual(int(a[k+"hits"])-int(baseline[k+"hits"]), int(a[k+"added"])-int(a[k+"removed"]))
      for actor in ws.ACTORS:
        k = actor.name + "_"
        hits = float(r[k+"hits_mean_m"])
        base = self.traces[key[0], key[1], "pace"]
        self.assertTrue(0. <= float(r[k+"stopped_mean_m"]) <= hits <= 4.)
        self.assertAlmostEqual(hits - float(base[k+"hits_mean_m"]), float(r[k+"added_mean_m"])-float(r[k+"removed_mean_m"]), delta=2e-5)

  def test_first_ten_seconds_match_previous_report(self):
    prior = load("junction_resume", ("observation", "plant", "method", "line_m"))
    compared = 0
    for (ms, plant, method, line), row in self.lines.items():
      if ms not in ("3000", "4000"):
        continue
      old = prior["late"+ms[0], plant, method, line]
      for field in row.keys() & old.keys():
        time_key = "crossing_s" if field == "crossing_kph" else field
        beyond = time_key in ("restart_s", "crossing_s") and float(old[time_key] or "inf") > ws.RED_END
        self.assertEqual(row[field], "" if beyond else old[field], (ms, plant, method, line, field))
      compared += 1
    self.assertEqual(compared, 24)

  def test_exposed_despite_no_entry_at_far_anchor(self):
    early = self.lines["3600", "nominal", "continue", "36.0"]
    later = self.lines["3650", "nominal", "continue", "36.0"]
    self.assertEqual((early["before_green"], later["before_green"]), ("False", "True"))
    self.assertTrue(0. < float(early["stop_gap_m"]) < .003)
    a, b = (self.traces["3600", "nominal", m] for m in METHODS)
    self.assertLess(float(b["red_width_m"]), float(a["red_width_m"]))
    # Three discrete anchors alone give the opposite ranking.
    totals = [sum(int(self.lines["3600", "nominal", m, str(s)]["car_hits"]) for s in ws.STATIONS) for m in METHODS]
    self.assertEqual(totals, [40, 36])
    self.assertGreater(float(b["car_hits_mean_m"]), float(a["car_hits_mean_m"]))
    self.assertGreater(float(b["car_stopped_mean_m"]), 0.)
    slow = [self.lines[ms, "slow", "continue", "36.0"] for ms in ("3100", "3150")]
    self.assertEqual([s["before_green"] for s in slow], ["False", "True"])
    self.assertTrue(0. < float(slow[0]["stop_gap_m"]) < .09)
    self.assertTrue(-.06 < float(slow[1]["stop_gap_m"]) < 0.)

  def test_main_denominators_exclude_adaptive_samples(self):
    for method, counts in zip(METHODS, ((66, 953, 3, 790, 3), (55, 890, 253, 889, 408)), strict=True):
      group = [r for r in self.lines.values() if r["method"] == method and r["grid"] == "True"]
      self.assertEqual(len(group), 66)
      self.assertEqual(sum(r["before_green"] == "True" for r in group), counts[0])
      for k, total in zip(("person_hits", "person_stopped", "car_hits", "car_stopped"), counts[1:], strict=True):
        self.assertEqual(sum(int(r[k]) for r in group), total)
