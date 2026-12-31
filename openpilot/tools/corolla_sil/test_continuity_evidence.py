"""Coverage and evidence invariants for the closed-loop outage comparisons."""
from itertools import product
import unittest
from xml.etree import ElementTree

from openpilot.tools.corolla_sil import continuity as con, continuity_plot, continuity_replay, continuity_window as window, view_restart
from openpilot.tools.corolla_sil.test_moving_replay_evidence import ROOT, read


class TestContinuityEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.data = read("continuity_replay")
    cls.by_id = {(r["run"], r["fault"], r["policy"]): r for r in cls.data}
    cls.twins = read("continuity_twins")
    cls.window = read("continuity_window")
    cls.events = read("continuity_event")

  def test_factorial(self):
    self.assertEqual(len(self.data), 144)
    self.assertEqual(set(self.by_id), set(product(view_restart.STOPS, con.FAULTS, con.POLICIES)))
    pairs = read("continuity_pairs")
    self.assertEqual(len(pairs), 108)
    self.assertEqual({(r["run"], r["fault"], r["policy"]) for r in pairs},
                     set(product(view_restart.STOPS, con.FAULTS, con.POLICIES[1:])))
    for p in pairs:
      a = self.by_id[p["run"], p["fault"], "flag"]
      b = self.by_id[p["run"], p["fault"], p["policy"]]
      self.assertEqual(min(float(r["until_s"]) for r in (a, b)), float(p["common_s"]))
      if p["first_line_s"]:
        self.assertLessEqual(float(p["first_line_s"]), float(p["common_s"]))
        self.assertGreaterEqual(float(p["first_line_s"]), float(b["return_s"]))

  def test_different_clocks(self):
    ends = {"96": 16., "107": 15.8, "104": 15.8, "84": 11.5}
    for r in self.data+self.window:
      end = float(r["until_s"])
      hits = [float(r[k]) for k in ("contact_s", "gps_contact_s") if r[k]]
      self.assertEqual(end, min([ends[r["run"]], *hits]))
      for k in ("release_s", "relock_s", "move_s", "launch_s", "rear_s", "report_s"):
        if r[k]:
          self.assertLessEqual(float(r[k]), end+1e-5)
      self.assertLessEqual(int(r["agree_blank"]), int(r["agree"]))
      self.assertLessEqual(int(r["agree"]), int(r["frames"]))
      if r["return_s"]:
        self.assertAlmostEqual(float(r["return_s"])-float(r["loss_s"]), 4.)
        if r["release_s"]:
          required = 0. if r["policy"] == "flag" else .2
          self.assertGreaterEqual(float(r["release_s"])-float(r["return_s"]), required-1e-8)
      if r["move_s"]:
        self.assertGreaterEqual(float(r["move_s"]), float(r["launch_s"]))
        self.assertGreaterEqual(float(r["travel_m"]), .1-1e-5)
      for prefix in ("", "gps_"):
        hit = bool(r[prefix+"contact_s"])
        self.assertEqual(hit, bool(r[prefix+"impact_kph"]))
        self.assertEqual(hit, bool(r[prefix+"contact_ids"]))

  def test_hazard_and_vacancy_have_identical_deliveries(self):
    self.assertEqual(len(self.twins), 16)
    self.assertEqual({(r["run"], r["policy"]) for r in self.twins}, set(product(view_restart.STOPS, con.POLICIES)))
    for r in self.twins:
      masked, clear = [self.by_id[r["run"], f, r["policy"]] for f in ("common", "clear")]
      self.assertEqual(r["identical"], "True")
      self.assertEqual(r["common_s"], masked["until_s"])
      self.assertEqual(r["contact_s"], masked["contact_s"])
      self.assertEqual(r["gps_contact_s"], masked["gps_contact_s"])
      self.assertEqual(int(r["decisions"]), (int(r["ticks"])-1)//5+1)
      self.assertEqual(int(r["blank_arrivals"]), int(masked["frames"]))
      for field in ("release_s", "launch_s", "move_s"):
        self.assertEqual(masked[field], clear[field])
      self.assertFalse(clear["contact_s"] or clear["gps_contact_s"])
      self.assertEqual(clear["frames"], clear["agree_blank"])
      self.assertEqual(bool(clear["move_s"]), r["policy"] != "any")

  def test_replayed_and_reticked_blank(self):
    for run in view_restart.STOPS:
      stale, current = [self.by_id[run, f, "monitor"] for f in ("stale", "common")]
      self.assertEqual(stale["eligible"], "0")
      self.assertFalse(stale["release_s"] or stale["launch_s"])
      self.assertEqual(current["eligible"], current["frames"])
      self.assertTrue(current["launch_s"])
      self.assertEqual(stale["frames"], stale["agree_blank"])

  def test_unflagged_matches_historical_outage(self):
    saved = {(r["run"], r["pose"]): r for r in read("view_restart") if r["arm"] == "out"}
    for run, policy in product(view_restart.STOPS, con.POLICIES):
      row = self.by_id[run, "unmarked", policy]
      self.assertEqual(int(row["extra_ticks"]), 0)
      self.assertFalse(row["loss_s"] or row["return_s"] or row["release_s"])
      for prefix, pose in (("", "integrated"), ("gps_", "gps")):
        for k in ("contact_s", "impact_kph"):
          self.assertEqual(row[prefix+k], saved[run, pose][k])

  def test_glimpse_fails_after_confirmation(self):
    for run in ("107", "96", "104"):
      once, continuous = [self.by_id[run, "glimpse", p] for p in ("agree", "monitor")]
      self.assertTrue(once["contact_s"] and once["gps_contact_s"])
      self.assertFalse(continuous["launch_s"])
      self.assertAlmostEqual(float(continuous["relock_s"])-float(once["release_s"]), .1)

  def test_timeline_and_geometric_contact(self):
    for fault, policy in continuity_replay.EVENTS:
      trace = [r for r in self.events if (r["fault"], r["policy"]) == (fault, policy)]
      row = self.by_id["107", fault, policy]
      self.assertEqual(trace[0]["t"], row["loss_s"])
      self.assertLess(float(row["until_s"])-float(trace[-1]["t"]), .01001)
      for r in trace:
        if r["launch"] == "True":
          self.assertEqual(row["launch_s"], r["t"])
        if r["extra"] == "True":
          self.assertTrue(r["line_m"] and r["blocked"] == "True")
    report = self.by_id["107", "common", "monitor"]
    rows = read("continuity_geometry")
    last = rows[-1]
    self.assertEqual(report["gps_contact_s"], last["time_s"])
    self.assertEqual(report["gps_impact_kph"], last["speed_kph"])
    self.assertEqual(report["gps_contact_ids"], "83")
    self.assertFalse(report["contact_s"])
    self.assertAlmostEqual(float(last["gps_x_m"]), 1.2)
    self.assertLess(float(last["gps_ahead_m"]), .3)
    self.assertGreater(float(last["integrated_x_m"]), 2.8)
    svg = continuity_plot.render(rows, report)
    ElementTree.fromstring(svg)
    self.assertEqual(svg, (ROOT/"continuity_geometry.svg").read_text())

  def test_delayed_content_window(self):
    self.assertEqual(len(self.window), 36)
    self.assertEqual({(r["run"], int(r["blind"]), r["policy"]) for r in self.window},
                     set(product(window.RUNS, window.LENGTHS, window.POLICIES)))
    for r in self.window:
      self.assertAlmostEqual(float(r["delivery_s"]), float(r["return_s"])+int(r["blind"])*.1)
      self.assertEqual(r["delivery_before_end"] == "True", float(r["delivery_s"]) <= float(r["until_s"]))
      if r["report_s"]:
        self.assertGreaterEqual(float(r["report_s"]), float(r["delivery_s"]))
      if r["policy"] == "any" and r["release_s"]:
        self.assertGreaterEqual(float(r["release_s"])-float(r["delivery_s"]), .2-1e-8)
