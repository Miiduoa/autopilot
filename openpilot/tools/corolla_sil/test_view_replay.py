"""Cross-check online SIL outcomes, alternate horizons, signal loss and chart geometry."""
from itertools import product
import unittest
from xml.etree import ElementTree

from openpilot.tools.corolla_sil import view_plot, view_replay, view_stress
from openpilot.tools.corolla_sil.test_moving_replay_evidence import ROOT, read


class TestCameraEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.data = read("view_replay")
    cls.table = {(r["run"], r["profile"]): r for r in cls.data}
    cls.pairs = read("view_pairs")
    cls.follow = {(r["run"], r["profile"]): r for r in read("view_follow")}
    cls.stress = read("view_stress")

  def test_scenarios_match_previous_movies_and_vehicles(self):
    old = {r["run"]: r for r in read("focus_replay") if r["mode"] == "prior"}
    self.assertEqual([(r["run"], r["profile"]) for r in self.data], list(product(old, view_replay.PROFILES)))
    self.assertEqual(len(self.table), 288)
    for r in self.data:
      base = old[r["run"]]
      for k in ("seq", "start", "end", "plant", "initial_kph", "delay_s"):
        self.assertEqual(r[k], base[k])

  def test_sensor_counts_stop_at_earlier_contact(self):
    for r in self.data+self.stress:
      end = (int(r["end"])-int(r["start"]))/10.
      for pose in ("", "gps_"):
        if r[pose+"contact_s"]:
          end = min(end, float(r[pose+"contact_s"]))
          self.assertEqual(float(r[pose+"gap_m"]), 0.)
          self.assertTrue(r[pose+"impact_kph"])
      self.assertEqual(float(r["until_s"]), end)
      self.assertLessEqual(abs((int(r["frames"])-1) - 10*end), 1.00001)
      self.assertLessEqual((int(r["frames"])-1)/10., end+.00001)
      self.assertLessEqual(int(r["hidden"])+int(r["visible"]), int(r["projected"]))
      self.assertLessEqual(int(r["received"]), int(r["visible"]))
      self.assertLessEqual(int(r["partial"]), int(r["projected"]))

  def test_pairs_only_compare_like_intervals(self):
    expected = [(n, a, b) for n in dict.fromkeys(r["run"] for r in self.data) for a, b in view_replay.PAIRS]
    self.assertEqual([(r["run"], r["base"], r["other"]) for r in self.pairs], expected)
    for p in self.pairs:
      a, b = (self.table[p["run"], p[k]] for k in ("base", "other"))
      common = min(float(r["until_s"]) for r in (a, b))
      self.assertEqual(float(p["common_s"]), common)
      self.assertEqual(int(p["frames"]), min(int(r["frames"]) for r in (a, b)))
      self.assertLessEqual(int(p["different"]), int(p["frames"]))
      self.assertEqual(bool(p["box_s"]), int(p["different"]) > 0)
      if p["box_s"]:
        self.assertLessEqual(float(p["box_s"]), common+.00001)
      if p["changed_before_end"] == "False":
        self.assertEqual((float(p["slower_kph"]), float(p["faster_kph"])), (0., 0.))
      else:
        self.assertLessEqual(float(p["line_s"]), common+.00001)
      for k in ("base", "other"):
        rear = self.follow[p["run"], p[k]]
        hit = p["rear_"+k+"_contact_s"]
        if hit:
          self.assertLessEqual(float(hit), common+.00001)
          self.assertEqual(hit, rear["d15_contact_s"])
        if self.table[p["run"], p[k]]["until_s"] == p["common_s"]:
          self.assertEqual(hit, rear["d15_contact_s"])

  def test_follower_truncation_and_thresholds(self):
    self.assertEqual(list(self.follow), list(self.table))
    for name, r in self.follow.items():
      t, limit = float(r["last_tick_s"]), float(self.table[name]["until_s"])
      self.assertTrue(-1e-5 <= limit-t <= .01001)
      for lag in (10, 15, 20):
        key = f"d{lag}_"
        gap = float(r[key+"critical_gap_m"])
        hit = r[key+"contact_s"]
        if hit:
          self.assertGreaterEqual(gap, 9.99999)
          self.assertLessEqual(float(hit), t+.00001)
          self.assertEqual(float(r[key+"min_gap_m"]), 0.)
        else:
          self.assertLessEqual(gap, 10.00001)
          self.assertAlmostEqual(float(r[key+"min_gap_m"])+gap, 10., delta=.000011)

  def test_no_dropped_frame_is_backfilled(self):
    self.assertEqual([(r["run"], r["profile"]) for r in self.stress], list(product(view_stress.RUNS, view_stress.MODES)))
    for r in self.stress:
      ref = self.table[r["run"], "live40"]
      self.assertEqual(int(r["common_frames"]), min(int(r["frames"]), int(ref["frames"])))
      self.assertEqual(float(r["common_s"]), min(float(r["until_s"]), float(ref["until_s"])))
      if r["profile"] == "live40":
        for k, v in ref.items():
          self.assertEqual(v, r[k], k)
      if r["profile"] == "drop_three":
        at = (int(r["reference_capture"])-int(r["start"]))/10.
        self.assertEqual(float(r["tracker_first_s"]), at)
        self.assertLess(int(r["tracker_boxes"]), int(r["visible"]))
        self.assertGreaterEqual(float(r["line_s"])+.00001, at+float(r["delay_s"]))
      else:
        self.assertEqual((r["tracker_boxes"], r["tracker_different"], r["tracker_first_s"]),
                         (r["visible"], r["different"], r["box_s"]))

  def test_losing_first_three_images_changes_each_of_the_five_contacts(self):
    for r in self.stress:
      if r["profile"] == "drop_three" and r["run"] in ("77", "78", "86", "88", "89"):
        base = self.table[r["run"], "live40"]
        self.assertGreater(float(r["impact_kph"]), float(base["impact_kph"]))
        self.assertAlmostEqual(float(r["wait_s"])-float(base["wait_s"]), .5)

  def test_event_plot_and_spatial_contact(self):
    trace = read("view_event")
    svg = view_plot.render(trace)
    self.assertEqual(svg, (ROOT/"view_event.svg").read_text(encoding="utf-8"))
    self.assertEqual(ElementTree.fromstring(svg).attrib["role"], "img")
    for i, r in enumerate(trace[:-1]):
      self.assertAlmostEqual(float(r["time_s"]), i*.1)
    last = trace[-1]
    hit = self.table["78", "live40"]
    self.assertEqual((last["time_s"], last["live40_speed"]), (hit["contact_s"], hit["impact_kph"]))
    self.assertEqual((hit["contact_id"], hit["contact_type"]), ("8", "side"))
    self.assertEqual(abs(float(last["p8_x"])), 1.2)
    self.assertTrue(0 < float(last["live40_front_m"])-float(last["p8_z"]) < 4.63)
    self.assertGreater(float(last["live64_front_m"])-float(last["p8_z"]), 4.93)
    self.assertLess(float(self.follow["78", "live40"]["d15_contact_s"]), float(last["time_s"]))

  def test_same_rear_threshold_across_all_windows(self):
    expected = {"fixed64": (17, 12, 0, 17), "live64": (15, 12, 0, 15),
                "fixed40": (14, 13, 6, 18), "live40": (14, 12, 6, 18)}
    for mode, counts in expected.items():
      original = {n: r for (n, m), r in self.table.items() if m == mode and not n.startswith("c")}
      hit = {n for n, r in original.items() if r["contact_s"]}
      gps = {n for n, r in original.items() if r["gps_contact_s"]}
      rear = {n for n in original if self.follow[n, mode]["d15_contact_s"]}
      self.assertEqual((len(hit), len(gps), len(rear), len(hit | gps | rear)), counts)
      self.assertTrue(all(original[n]["seq"] == "15" for n in hit | gps | rear))
      if mode.endswith("40"):
        self.assertEqual(rear, {"72", "73", "74", "78", "84", "85"})
        self.assertEqual(rear-(hit | gps), {"74", "84", "85"})
      controls = [v for (n, m), v in self.follow.items() if m == mode and n.startswith("c")]
      self.assertEqual(len(controls), 36)
      self.assertEqual(sum(bool(v["d15_contact_s"]) for v in controls), 3 if mode.startswith("live") else 1)

  def test_reprojection_can_reverse_the_result_of_a_pair(self):
    sets = {name: {n for (n, m), r in self.table.items() if m == name and r["contact_s"]}
            for name in view_replay.PROFILES}
    self.assertEqual(sets["fixed64"]-sets["live64"], {"79", "81"})
    self.assertEqual(sets["fixed40"], sets["live40"])
    self.assertEqual(sets["live64"]-sets["live40"], {"74", "75", "84", "85"})
    self.assertEqual(sets["live40"]-sets["live64"], {"78", "79", "81"})
    for n in ("78", "79", "81"):
      self.assertEqual(self.table[n, "live40"]["contact_id"], "8")

  def test_sampling_resolution_can_change_rear_contact(self):
    data = {r["profile"]: r for r in self.stress if r["run"] == "c13_279_nominal_5"}
    self.assertAlmostEqual(float(data["live40"]["rear_other_min_gap_m"]), .25026)
    self.assertFalse(data["live40"]["rear_other_contact_s"])
    self.assertEqual(data["dense"]["rear_other_contact_s"], "5.20996")
    self.assertEqual((data["dense"]["wait_s"], data["live40"]["wait_s"]), ("0.7", "0.5"))
