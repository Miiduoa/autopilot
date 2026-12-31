"""Keep the adverse outcomes, matched coverage and first-command evidence reproducible."""
from itertools import product
import unittest
from xml.etree import ElementTree

from openpilot.tools.corolla_sil import cruise_restart as cr, departure_hold as dh, departure_plot
from openpilot.tools.corolla_sil.test_moving_replay_evidence import ROOT, read


def seconds(value):
  return "" if value is None else str(value/100.)


def key(row):
  return tuple(row[k] for k in ("plant", "delay_s", "world", "cut_s", "return_s", "method"))


class TestDepartureEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.main = read("departure_hold")
    cls.confirm = read("departure_confirm")
    cls.delays = read("departure_timing")
    cls.rows = cls.main + cls.confirm + cls.delays
    cls.table = {key(r): r for r in cls.rows}

  def test_grid(self):
    expected = set()
    for v, scene in product(cr.PLANTS, dh.scenes()):
      methods = (*dh.MODES, "confirm") if scene.cut in dh.CONFIRM_CUTS else dh.MODES
      for m in methods:
        delays = (cr.PLANTS[v].launch_delay,)
        if v == "nominal" and scene.cut in dh.TIMING_CUTS and m != "confirm":
          delays += tuple(d/100. for d in dh.DELAYS)
        for delay in delays:
          expected.add((v, str(delay), scene.world, seconds(scene.cut), seconds(scene.back), m))
    self.assertEqual((len(self.main), len(self.confirm), len(self.delays)), (138, 28, 24))
    self.assertEqual(len(self.table), 190)
    self.assertEqual(set(self.table), expected)

  def test_prior_run_and_distinct_vote_counts(self):
    previous = {(r["plant"], r["trial"], r["cut_s"]): r for r in read("lead_stability") if r["mode"] == "progress"}
    matched = 0
    for r in self.main:
      reference = r["plant"], r["world"], r["cut_s"]
      if r["method"] != "progress" or r["return_s"] or reference not in previous:
        continue
      saved = previous[reference]
      for k in r.keys() & saved.keys():
        self.assertEqual(r[k], saved[k])
      self.assertEqual(r["latch_extra_ticks"], "0")
      self.assertGreater(int(r["extra_ticks"]), 0)
      matched += 1
    self.assertEqual(matched, 16)

  def test_authority_and_receipt(self):
    for r in self.rows:
      self.assertEqual([r[k] for k in ("blocked", "can_invalid", "rx_invalid")], ["0"]*3)
      self.assertEqual(r["end_s"], r["contact_s"] or "21.99")
      self.assertEqual(bool(r["contact_s"]), bool(r["impact_kph"]))
      self.assertEqual(bool(r["extra_s"]), int(r["latch_extra_ticks"]) > 0)
      if r["request_s"]:
        self.assertNotEqual(r["method"], "progress")
        delay = 5 if r["method"] == "confirm" else 0
        self.assertEqual(round(float(r["request_s"])*100), round(float(r["cut_s"])*100)+delay)
        if r["method"] == "stopped":
          self.assertEqual(r["wheel_stop"], "True")
      if r["extra_s"]:
        self.assertGreaterEqual(float(r["extra_s"]), float(r["request_s"]))
        self.assertGreaterEqual(float(r["receipt_s"]), float(r["extra_s"]))
        self.assertLessEqual(float(r["receipt_s"])-float(r["extra_s"]), .020001)
        self.assertTrue(all(r[k] for k in ("was_control", "now_control", "was_pcm", "now_pcm")))
      else:
        self.assertFalse(any(r[k] for k in ("was_control", "now_control", "was_pcm", "now_pcm", "receipt_s")))

  def test_identical_observations_and_different_physical_outcomes(self):
    pairs = read("departure_pairs")
    self.assertEqual({key(r) for r in pairs}, {k for k in self.table if k[2] != "roll8"})
    for r in pairs:
      v, delay, _, cut, back, method = key(r)
      a = self.table[v, delay, "roll8", cut, back, method]
      b = self.table[key(r)]
      self.assertEqual(r["a_contact"], str(bool(a["contact_s"])))
      self.assertEqual(r["b_contact"], str(bool(b["contact_s"])))
      self.assertEqual((int(r["common_ticks"])+4)//5, int(r["same_packets"]))
      self.assertEqual(a["launch_s"], b["launch_s"])
      self.assertEqual(r["different_gap_s"], cut if b["world"] == "exit" else "10.01")

  def test_precise_departure_timing(self):
    a, b = [self.table["nominal", "0.75", "ghost", "11.75", "", m] for m in ("progress", "depart")]
    self.assertEqual(a["impact_kph"], "14.25773")
    self.assertEqual(b["move_m"], "0.02249")
    self.assertEqual([b[k] for k in ("timer_s", "request_s", "launch_s", "wheel_s", "negative_s", "extra_s", "restop_s")],
                     ["0.71", "11.75", "11.79", "11.82", "11.97", "12.0", "12.48"])
    self.assertEqual((b["was_pcm"], b["now_pcm"]), ("0.075", "-0.069"))
    self.assertFalse(b["renewed_s"])
    self.assertFalse(b["contact_s"])
    self.assertEqual(b["terminal_stop"], "True")

  def test_loss_just_before_motion_is_not_universal(self):
    for scene in dh.WORLDS:
      early = self.table["nominal", "0.68", scene, "11.75", "", "stopped"]
      late = self.table["nominal", "0.91", scene, "11.75", "", "stopped"]
      self.assertEqual((early["wheel_stop"], late["wheel_stop"]), ("False", "True"))
      self.assertTrue(early["contact_s"])
      self.assertFalse(late["contact_s"])
      self.assertGreater(float(late["move_m"]), 0.)

  def test_single_missing_delivery(self):
    for v in cr.PLANTS:
      for world in dh.WORLDS:
        a, b = [self.table[v, str(cr.PLANTS[v].launch_delay), world, "12.1", "12.15", m] for m in ("depart", "confirm")]
        self.assertFalse(a["contact_s"])
        self.assertTrue(a["request_s"])
        self.assertFalse(b["request_s"])
        self.assertEqual(bool(b["contact_s"]), world == "ghost")
        if world == "roll8":
          self.assertGreater(float(b["move_m"]), float(a["move_m"])+5.)

  def test_extend_all_moving_runs_with_remaining_leads(self):
    expected = {key(r) for r in self.rows if r["world"] != "exit" and not r["contact_s"] and r["terminal_stop"] == "False"}
    extended = read("departure_extended")
    self.assertEqual(len(extended), 2)
    self.assertEqual({key(r) for r in extended}, expected)
    for r in extended:
      self.assertEqual(r["at_2199_kph"], self.table[key(r)]["last_kph"])
      self.assertEqual((r["terminal_stop"], r["end_s"], r["contact_s"]), ("True", "31.99", ""))
      self.assertGreater(float(r["restop_s"]), 21.99)

  def test_plot_rebuild_and_event_series(self):
    events = read("departure_events")
    svg = departure_plot.render(events)
    self.assertEqual(ElementTree.fromstring(svg).attrib["role"], "img")
    self.assertEqual(svg, (ROOT/"departure_pcm.svg").read_text(encoding="utf-8"))
    with self.assertRaises(ValueError):
      departure_plot.render(events[:-1])
    ticks = {(r["method"], round(float(r["t"])*100)): r for r in events}
    for i in range(1165, 1200):
      a, b = (ticks[m, i] for m in ("progress", "depart"))
      self.assertEqual(b["latch"], str(int(i >= 1175)))
      self.assertEqual(b["extra"], "0")
      for field in ("control", "sent", "pcm", "v_kph", "dx_mm", "timer", "permit"):
        self.assertEqual(a[field], b[field])
    self.assertEqual(ticks["depart", 1200]["extra"], "1")
    self.assertEqual(ticks["depart", 1248]["v_kph"], "0.0")
    self.assertGreater(float(ticks["progress", 1248]["v_kph"]), .7)

  def test_earlier_stop_can_send_a_weaker_first_request(self):
    late = read("departure_late")
    sample = {(r["plant"], r["method"], round(float(r["t"])*100)): r for r in late}
    for v in cr.PLANTS:
      first = sample[v, "depart", 1450]
      previous = sample[v, "progress", 1450]
      self.assertEqual(first["a_target"], previous["a_target"])
      self.assertLess(float(previous["accel_cmd"]), float(first["accel_cmd"]))
      self.assertEqual(sample[v, "depart", 1452]["acc_sent"], "1.0")
      self.assertLess(float(sample[v, "progress", 1452]["pcm_cmd"]), float(sample[v, "depart", 1452]["pcm_cmd"]))
      for mode in ("progress", "depart", "confirm"):
        self.assertTrue(self.table[v, str(cr.PLANTS[v].launch_delay), "ghost", "14.5", "", mode]["contact_s"])

  def test_hypothetical_followers_only_for_clear_lane_exits(self):
    rows = read("departure_rear")
    grid = {(key(r), float(r["lag_s"]), float(r["brake"])) for r in rows}
    expected = set(product((key(r) for r in self.rows if r["world"] == "exit"), (.5, 1.5), (.75, 2.5)))
    self.assertEqual(len(rows), 88)
    self.assertEqual(grid, expected)
    for r in rows:
      self.assertEqual(bool(r["contact_s"]), float(r["loss_m"]) >= 1.)
      self.assertEqual(bool(r["contact_s"]), bool(r["closing_kph"]))
      if r["contact_s"]:
        self.assertLess(float(r["contact_s"])+float(r["cut_s"]), 22.)
        self.assertNotEqual(r["method"], "progress")

  def test_benefits_and_costs_by_method(self):
    for m, contacts, idle, added, rear in zip(dh.MODES, (24, 16, 4), (0, 1, 6), (0, 11, 32), (0, 0, 11), strict=True):
      rows = [r for r in self.main if r["method"] == m]
      empty = [r for r in rows if r["world"] == "exit"]
      self.assertEqual((len(rows), len(empty)), (46, 6))
      self.assertEqual(sum(bool(r["contact_s"]) for r in rows), contacts)
      self.assertEqual(sum(bool(r["extra_s"]) for r in rows), added)
      self.assertEqual(sum(r["terminal_stop"] == "True" for r in empty), idle)
      self.assertEqual(sum(bool(r["contact_s"]) for r in read("departure_rear") if r["method"] == m), rear)

  def test_first_command_can_increase(self):
    rows = [r for r in self.main if r["method"] == "depart" and r["extra_s"]]
    higher = [r for r in rows if float(r["now_pcm"]) > float(r["was_pcm"])]
    self.assertEqual(sum(float(r["now_control"]) > float(r["was_control"]) for r in rows), 12)
    self.assertEqual(len(higher), 19)
    self.assertEqual(sum(float(r["was_pcm"]) < 0. for r in higher), 6)
    self.assertEqual({r["cut_s"] for r in higher}, {"12.1", "13.25", "14.5"})

  def test_comparison_of_matching_cases_only(self):
    keys = {key(r)[:-1] for r in self.confirm}
    self.assertEqual(len(keys), 28)
    for method, count in zip((*dh.MODES, "confirm"), (16, 8, 2, 4), strict=True):
      rows = [self.table[(*k, method)] for k in keys]
      self.assertEqual(sum(bool(r["contact_s"]) for r in rows), count)
      self.assertEqual(sum(r["world"] == "exit" for r in rows), 4)
