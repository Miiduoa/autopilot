"""Cross-check recovery probe pairs against the frozen delivery and recheck experiments."""
from collections import Counter
from itertools import product
import unittest

from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


class TestRecorded(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    result = read("recovery_recorded")
    cls.pairs = list(zip(result[::2], result[1::2], strict=True))
    cls.det = [(a, b) for a, b in cls.pairs if a["source"] != "labels" and a["method"].startswith("approach")]
    cls.controls = [(a, b) for a, b in cls.pairs if a["method"].startswith("control")]

  def test_previous_report_exact_and_fixed_conditions(self):
    self.assertEqual((len(self.pairs), len(self.det), len(self.controls)), (192, 108, 48))
    for (base, changed), saved in zip(self.pairs, read("moving_recheck"), strict=True):
      self.assertEqual({k: base[k] for k in saved}, saved)
      self.assertEqual([base["duration_s"], changed["duration_s"]], ["0", "3"])
      for k in ("run", "method", "seq", "plant", "start", "end", "source", "initial_kph", "set_kph", "hold",
                "separate_baseline", "same_speed_trace", "can_invalid_ticks", "last_invalid_tick", "first_enabled_tick"):
        self.assertEqual(base[k], changed[k])
      self.assertEqual(base["changed_ticks"], base["probe_ticks"])
      self.assertEqual(int(base["all_reductions"]), 0)
      self.assertEqual(changed["separate_baseline"] == "True", int(changed["all_reductions"]) > 0)
      self.assertEqual(bool(changed["first_reduction_s"]), int(changed["changed_ticks"]) > 0)
      self.assertEqual(bool(changed["first_full_s"]), int(changed["all_reductions"]) > 0)
      self.assertLessEqual(int(changed["changed_ticks"]), int(changed["probe_ticks"]))
      self.assertLessEqual(int(changed["changed_ticks"]), int(changed["all_reductions"]))
      if changed["first_reduction_s"]:
        self.assertEqual(changed["first_full_s"], changed["first_reduction_s"])
        self.assertLessEqual(float(changed["first_reduction_s"]), float(changed["end_s"]))
      elif changed["first_full_s"]:
        self.assertGreater(float(changed["first_full_s"]), float(changed["end_s"]))
      if changed["separate_baseline"] == "False":
        for k in base.keys() - {"duration_s", "probe_ticks"}:
          self.assertEqual(base[k], changed[k])

  def test_different_clocks_and_reused_trajectories(self):
    self.assertEqual(sum(b["separate_baseline"] == "True" for _, b in self.pairs), 66)
    self.assertEqual(sum(b["same_speed_trace"] == "False" for _, b in self.pairs), 38)
    self.assertEqual(sum(bool(b["first_reduction_s"]) for _, b in self.pairs), 59)
    self.assertEqual(sum(int(b["changed_ticks"]) for _, b in self.pairs), 964)
    self.assertEqual(sum(int(b["all_reductions"]) for _, b in self.pairs), 1676)
    self.assertEqual({int(b["run"]) for _, b in self.pairs if b["first_full_s"] and not b["first_reduction_s"]},
                     {48, 49, 52, 53, 68, 74, 104})
    self.assertEqual(sum(b["same_speed_trace"] == "True" and bool(b["first_reduction_s"]) for _, b in self.pairs), 28)

  def test_contacts_do_not_disappear(self):
    for a, b in self.pairs:
      for field in ("contact", "contact_id", "gps_contact", "terminal_stop"):
        self.assertEqual(a[field], b[field])
    for delay, counts in (("0", (19, 18, 17, 10)), ("1", (20, 20, 19, 9)), ("3", (18, 17, 23, 9))):
      for j in (0, 1):
        series = [p[j] for p in self.det if p[j]["method"].endswith(delay)]
        self.assertEqual(len(series), 36)
        self.assertEqual((sum(bool(r["contact_id"]) for r in series), sum(float(r["impact_kph"] or 0.) > 0. for r in series),
                          sum(r["gps_contact"] == "True" for r in series), sum(r["terminal_stop"] == "True" for r in series)), counts)
    self.assertEqual({int(a["run"]) for a, b in self.det if a["impact_kph"] != b["impact_kph"]}, {18, 19, 108})
    self.assertEqual(sum(float(b["impact_kph"]) < float(a["impact_kph"]) for a, b in self.det if b["contact_id"]), 3)
    self.assertEqual(sum(float(b["gps_impact_kph"]) > float(a["gps_impact_kph"]) for a, b in self.det if b["gps_impact_kph"]), 1)

  def test_scoring_offsets_and_closest_approach(self):
    for column in ("", "gps_"):
      for pair in self.pairs:
        for row in pair:
          mask = row[column+"contact_mask"]
          self.assertEqual(len(mask), 25)
          self.assertEqual(mask[12] == "1", row[column+"contact"] == "True")
          self.assertEqual(mask[12] == "1", row[column+"gap_m"] == "0.0")
      counts = Counter(s+t for a, b in self.det for s, t in zip(a[column+"contact_mask"], b[column+"contact_mask"], strict=True))
      self.assertEqual(counts, {"11": 1475, "00": 1220, "01": 3, "10": 2} if column else {"11": 1427, "00": 1272, "10": 1})
    self.assertEqual([row["gap_m"] for row in self.pairs[22]], ["0.09611", "0.08647"])
    self.assertEqual([row["gps_gap_m"] for row in self.pairs[22]], ["0.01121", "0.04246"])

  def test_controls_and_extra_restart(self):
    self.assertEqual(sum(float(b["peak_decel"]) >= 2. for _, b in self.controls), 16)
    self.assertTrue(all(a["peak_decel"] == b["peak_decel"] and b["contact"] == b["terminal_stop"] == "False" for a, b in self.controls))
    self.assertEqual([sum(int(p[j]["restarts"]) for p in self.det) for j in (0, 1)], [4, 5])
    self.assertEqual({int(b["run"]) for a, b in self.pairs if a["restarts"] != b["restarts"]}, {111})
    base, new = self.pairs[111]
    self.assertFalse(base["stop_s"])
    self.assertEqual((new["stop_s"], new["restart_s"], new["occupied_restarts"]), ("8.32", "9.47", "0"))
    self.assertEqual([r["gps_impact_kph"] for r in (base, new)], ["9.6576", "9.9007"])
    self.assertLess(float(new["gps_contact_s"]), float(new["stop_s"]))

  def test_independent_restart_replays(self):
    original = read("camera_pedestrian")
    rows = read("recovery_restart")
    grid = product((22, 111), (False, True), (0, 1, 3))
    for r, (run, check, duration) in zip(rows, grid, strict=True):
      self.assertEqual((r["run"], r["recheck"], r["duration_s"]), tuple(map(str, (run, check, duration))))
      if not check or duration != 1:
        prior = self.pairs[run][int(duration == 3)] if check else original[run]
        for key in r.keys() & prior.keys():
          self.assertEqual(r[key], prior[key], key)
      if run == 111 and check and duration:
        self.assertEqual((r["stop_s"], r["restart_s"], r["rest_ticks"], r["labeled_ticks"]), ("8.32", "9.47", "116", "116"))
        self.assertEqual((r["last_line_s"], r["loss_s"], r["passed_at_loss"], r["rest_line_ticks"]), ("7.35", "7.4", "False", "0"))
        self.assertEqual((r["positive_target_s"], r["positive_pcm_s"], r["rest_target_s"], r["rest_pcm_s"]), ("", "", "8.4", "8.4"))
        self.assertEqual((r["rest_person"], r["rest_nearest_s"], r["rest_gap_m"]), ("10", "9.47", "2.78989"))
      else:
        self.assertEqual((r["rest_ticks"], r["rest_gap_m"], r["rest_target_s"], r["rest_pcm_s"]), ("0", "", "", ""))

  def test_do_not_bridge_unlabelled_people_or_look_past_first_motion(self):
    from types import SimpleNamespace

    import numpy as np

    from openpilot.tools.corolla_sil.recovery_restart import at_rest

    cols = {k: np.zeros(21) for k in ("v_true", "x", "a_target", "acc_sent", "pcm_cmd")}
    cols["v_true"][12] = 1.
    cols["a_target"][13] = 1.
    cols["pcm_cmd"][8] = 1.
    result = SimpleNamespace(t=np.arange(21)/100., cols=cols)
    decisions = [SimpleNamespace(line=None) for _ in range(5)]
    gt = np.zeros((3, 9))
    gt[:, [0, 1, 8]] = [[0, 1, 6.], [1, 2, 7.], [2, 1, 1.5]]
    rec = at_rest(gt, result, decisions, .01, .20)
    self.assertEqual((rec["rest_ticks"], rec["labeled_ticks"], rec["rest_person"], rec["rest_nearest_s"]), (12, 1, 2, .1))
    self.assertAlmostEqual(rec["rest_gap_m"], 5.2)
    self.assertIsNone(rec["rest_target_s"])
    self.assertIsNone(rec["rest_pcm_s"])
    self.assertIsNone(at_rest(gt, result, decisions, .01, .09)["rest_gap_m"])
    gt[1, 1] = 1
    self.assertEqual(at_rest(gt, result, decisions, .01, .20)["labeled_ticks"], 12)
