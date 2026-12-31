"""Desktop-only forecast comparisons, with identity and hold counterexamples."""
from types import SimpleNamespace
import unittest

import numpy as np

from openpilot.tools.corolla_sil import crossing_replay as replay
from openpilot.tools.corolla_sil.moving_gate import Selection, Virtual
from openpilot.tools.corolla_sil.moving_replay import Decision
from openpilot.tools.corolla_sil.test_moving_projection import series, trajectory
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


def compare(old, new, travel, horizon):
  def plan(rows):
    return Virtual(tuple(rows), False, stopped_hold=12, recheck=True)
  x = np.interp(np.arange(10 * (len(travel)-1)+1)/10., np.arange(len(travel)), travel)
  gate = Selection(plan(new))
  log = []
  for tick in range(2 * len(new)-1):
    candidates = gate.at(tick, x[5*tick])
    line = next((z for z in candidates if z > x[5*tick]), None)
    log.append(Decision(candidates, line, 0., False))
  return replay.shadow(plan(old), SimpleNamespace(cols={"x": x}), log, horizon)


class TestReplay(unittest.TestCase):
  def test_confirmation_cannot_appear_at_the_first_capture(self):
    cloud = series(4.5-.1*np.arange(11))
    old, new = replay.schedules(cloud, trajectory(11), 5, 10)
    _, confirmed = replay.schedules(cloud, trajectory(11), 5, 10, require_prior=True)
    self.assertEqual(old, ((),)*6)
    self.assertEqual(new, ((),)*2 + ((10.,),)*4)
    self.assertEqual(confirmed, ((),)*3 + ((10.,),)*3)

  def test_more_observations_can_remove_a_nearer_held_line(self):
    rows = [(), (), (8.,), (), ()]
    later = rows[:3] + [(18.,), ()]
    info = compare(rows, later, [0., .25, .5, .75, 1.], .4)
    self.assertEqual(info["shadow_farther"], 3)
    self.assertEqual(info["first_difference_s"], .3)
    behind = rows[:3] + [(1.5,), ()]
    info = compare(rows, behind, [0., .25, .5, .75, 1.], .4)
    self.assertEqual(info["shadow_missing"], 3)

  def test_counter_differences_beyond_first_contact_are_separate(self):
    rows = [(), (), (8.,), (), ()]
    info = compare(rows, rows[:3] + [(4.,), ()], [0., .25, .5, .75, 1.], .25)
    self.assertEqual(info["first_difference_s"], .3)
    self.assertFalse(any(info[k] for k in info if k.startswith("shadow_")))


class TestCrossingPairs(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    result = read("crossing_replay")
    cls.pairs = list(zip(result[::2], result[1::2], strict=True))
    cls.approach = [(a, b) for a, b in cls.pairs if a["method"].startswith("approach")]
    cls.controls = [(a, b) for a, b in cls.pairs if a["method"].startswith("control")]

  def test_every_baseline_matches_both_previous_tables(self):
    self.assertEqual((len(self.pairs), len(self.approach), len(self.controls)), (156, 108, 48))
    first = [r for r in read("moving_recheck") if r["source"] != "labels"]
    second = [r for r in read("recovery_recorded") if r["source"] != "labels" and r["duration_s"] == "0"]
    for (a, b), orig, saved in zip(self.pairs, first, second, strict=True):
      self.assertEqual({k: a[k] for k in orig}, orig)
      self.assertEqual({k: a[k] for k in saved.keys() & a.keys()}, {k: saved[k] for k in saved.keys() & a.keys()})
      for k in ("run", "source", "method", "seq", "start", "end", "plant", "hold", "set_kph", "initial_kph",
                "extra_boxes", "extra_frames", "first_difference_s", "same_speed", "can_invalid_ticks", "last_invalid_tick", "first_enabled_tick"):
        self.assertEqual(a[k], b[k])
      self.assertEqual((a["extended"], b["extended"]), ("False", "True"))

  def test_report_counters_are_independent_of_motion(self):
    a, b = next(p for p in self.controls if p[0]["run"] == "145")
    self.assertEqual((a["passed_ticks"], b["passed_ticks"]), ("7", "9"))
    self.assertEqual((b["same_speed"], b["first_difference_s"]), ("True", ""))
    self.assertEqual(a["advanced_m"], b["advanced_m"])

  def test_common_prefix_and_cutoff(self):
    for a, b in self.pairs:
      self.assertLessEqual(int(b["extra_frames"]), int(b["extra_boxes"]))
      n = sum(int(v) for k, v in b.items() if k.startswith("shadow_"))
      self.assertLessEqual(n, int(b["checked_ticks"]))
      if b["first_difference_s"]:
        self.assertTrue(int(b["extra_boxes"]) > 0)
        self.assertEqual(n > 0, float(b["first_difference_s"]) <= float(b["end_s"]))
      else:
        self.assertEqual(n, 0)
        self.assertEqual(b["same_speed"], "True")
        for field in ("wait_s", "waiting_ticks", "contact_id", "gps_contact", "peak_decel", "advanced_m", "gap_m"):
          self.assertEqual(a[field], b[field])
      if not int(b["extra_boxes"]):
        self.assertEqual({**a, "extended": "True"}, b)
      for row in (a, b):
        for prefix in ("", "gps_"):
          self.assertEqual(row[prefix+"contact_mask"][12] == "1", row[prefix+"contact"] == "True")

  def test_contact_shifts_are_concentrated_and_include_a_new_side_contact(self):
    removed = {int(a["run"]): int(a["contact_id"]) for a, b in self.approach if a["contact_id"] and not b["contact_id"]}
    added = [(b["run"], b["contact_id"], b["contact_type"]) for a, b in self.approach if b["contact_id"] and not a["contact_id"]]
    self.assertEqual(added, [("111", "8", "side")])
    self.assertEqual(removed, {**dict.fromkeys((67, 69, 70, 102, 105, 139, 140, 142, 143), 86), 98: 56, 138: 83, 141: 83})
    self.assertEqual(sum(b["contact"] == "True" for _, b in self.approach), 46)
    self.assertEqual(sum(b["gps_contact"] == "True" for _, b in self.approach), 48)
    rises = [b["run"] for a, b in self.approach if a["impact_kph"] and b["impact_kph"] and float(b["impact_kph"]) > float(a["impact_kph"])]
    self.assertEqual(rises, ["25", "85"])
    self.assertEqual(sum(b["terminal_stop"] == "True" for _, b in self.approach), 49)
    self.assertEqual(sum(int(b["shadow_missing"]) for _, b in self.approach), 5)

  def test_comparison_controls(self):
    self.assertTrue(all(r["contact"] == r["gps_contact"] == "False" for pair in self.controls for r in pair))
    self.assertEqual([sum(float(p[i]["peak_decel"]) >= 2. for p in self.controls) for i in (0, 1)], [16, 15])
    self.assertEqual(sum(b["same_speed"] == "False" for _, b in self.controls), 16)

  def test_confirmed_and_extended_both_reproduce_all_original_metrics(self):
    checked = read("crossing_checked")
    for (a, b), prev, current in zip(self.pairs, checked[::2], checked[1::2], strict=True):
      # Extra detection counts and shadow columns describe the comparison, not the original vehicle.
      for key in a:
        if key.startswith("shadow_") or key in ("extra_frames", "extra_boxes", "same_speed", "first_difference_s"):
          continue
        self.assertEqual(a[key], prev[key])
      self.assertEqual((current["extended"], current["run"]), ("True", b["run"]))
      for key in ("extra_frames", "extra_boxes"):
        self.assertLessEqual(int(current[key]), int(b[key]))
      if current["extra_boxes"] == b["extra_boxes"]:
        self.assertEqual(b, current)
      if current["extra_boxes"] == "0":
        self.assertEqual(current, {**prev, "extended": "True"})
      for prefix in ("", "gps_"):
        self.assertEqual(current[prefix+"contact_mask"][12] == "1", current[prefix+"contact"] == "True")
      if not current["first_difference_s"]:
        self.assertEqual(current["same_speed"], "True")
        for field in ("wait_s", "waiting_ticks", "contact_id", "gps_contact", "peak_decel", "advanced_m", "gap_m"):
          self.assertEqual(prev[field], current[field])

  def test_confirmation_does_not_solve_moving_contacts(self):
    data = read("crossing_checked")
    pairs = [(a, b) for a, b in zip(data[::2], data[1::2], strict=True) if a["method"].startswith("approach")]
    self.assertEqual(len(pairs), 108)
    for prefix, count, saved in (("", 54, {"98", "138", "141"}), ("gps_", 57, {"98", "139"})):
      key = prefix + "contact"
      self.assertEqual(sum(b[key] == "True" for a, b in pairs), count)
      self.assertEqual({a["run"] for a, b in pairs if b[key] != a[key]}, saved)
      self.assertFalse(any(b[key] == "True" and a[key] == "False" for a, b in pairs))
      self.assertEqual(sum(float(b[prefix+"impact_kph"] or 0.) > 0. for a, b in pairs), count)
    drops = [a["impact_kph"] for a, b in pairs if b["contact"] != a["contact"]]
    self.assertEqual(drops, ["0.0", "0.58232", "0.0"])
    self.assertEqual(sum(b["contact_type"] == "side" for a, b in pairs), 36)
    self.assertEqual(sum(b["terminal_stop"] == "True" for a, b in pairs), 33)
    self.assertEqual(sum(b["same_speed"] == "False" for a, b in pairs), 46)
