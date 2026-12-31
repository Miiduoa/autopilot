"""Cross-check published decision, restart and screening tables without any external data."""
from collections import Counter
import unittest

from openpilot.tools.corolla_sil import test_moving_replay_evidence as replay


class TestDecisionTables(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    # No simultaneous first contacts occurred on these trajectories.
    cls.rows = replay.keyed(replay.read("moving_trace"))
    cls.departures = replay.read("moving_departures")

  def test_all_replays_and_cutoffs(self):
    saved = {}
    for src in ("public", "square", "faster", "controls"):
      stems = (["moving_controls"] if src == "controls" else [f"{prefix}_{src}_replay" for prefix in ("moving", "early")])
      for file in (*stems, "virtual_" + src, "restart_" + src):
        for key, row in replay.keyed(replay.read(file)).items():
          if key[4] in ("regionlets", "square", "faster") and key[-2:] in (
              ("either", 0), ("cross", 3), ("recenter", 3), ("combine", 3), ("restart", 12)):
            self.assertNotIn(key, saved)
            saved[key] = row
    self.assertEqual(len(self.rows), 260)
    self.assertEqual(self.rows.keys(), saved.keys())
    for key, r in self.rows.items():
      old = saved[key]
      for field in old.keys() & r.keys():
        self.assertEqual(r[field], old[field], (key, field))
      self.assertEqual(r["used_ticks"], old["waiting_ticks"])
      self.assertEqual(int(r["ticks"]), 1 + int(float(r["end_s"]) * 20. + .000001))
      self.assertEqual(int(r["matched_boxes"]) + int(r["unmatched_only"]), int(r["used_ticks"]))
      self.assertEqual(int(r["ties"]), 0)
      self.assertLessEqual(abs(float(r["sum_error_m"])), float(r["sum_abs_error_m"]) + 1e-5)
      self.assertEqual(r["person"], r["contact_ids"])
      self.assertEqual(r["enabled_s"], "0.51")
      for field in ("plan_decel_s", "pcm_decel_s", "plant_decel_s"):
        if r[field]:
          self.assertTrue(.51 <= float(r[field]) <= float(r["end_s"]))

  def test_first_contact_attribution(self):
    for r in self.rows.values():
      if not r["person"]:
        self.assertFalse(r["match_s"] or r["candidate_s"] or r["chosen_ticks"])
        continue
      seq = ("match_s", "candidate_s", "ahead_s", "chosen_s", "enabled_chosen_s")
      times = [float(r[k]) if r[k] else float("inf") for k in seq]
      self.assertEqual(times, sorted(times))
      self.assertEqual(bool(r["candidate_s"]), sum(int(r[k]) for k in ("behind_ticks", "nearer_ticks", "chosen_ticks")) > 0)
      self.assertEqual(bool(r["chosen_s"]), int(r["chosen_ticks"]) > 0)
      if r["chosen_s"]:
        self.assertAlmostEqual(float(r["chosen_s"]) + float(r["lead_s"]), float(r["end_s"]), places=4)
        self.assertLessEqual(float(r["chosen_s"]), float(r["last_chosen_s"]))
        self.assertLessEqual(float(r["last_chosen_s"]), float(r["end_s"]))
      if r["enabled_chosen_s"]:
        self.assertGreaterEqual(float(r["enabled_chosen_s"]), .55)
        self.assertGreaterEqual(float(r["gap_m"]), 0.)
        self.assertTrue(-3. <= float(r["forecast"]) <= -.5)
    for row in replay.read("moving_attribution"):
      key = next(iter(replay.keyed([row])))
      for old, new in (("person_id", "person"), ("match_s", "match_s"), ("selected_s", "candidate_s")):
        self.assertEqual(self.rows[key][new], row[old])

  def test_restarts_end_at_next_stop_or_cutoff(self):
    counts = Counter()
    for row in self.departures:
      key = next(iter(replay.keyed([row])))
      counts[key] += 1
      for name in self.rows[key].keys() & row.keys():
        self.assertEqual(self.rows[key][name], row[name])
      begin, end = float(row["restart_s"]), float(row["finish_s"])
      self.assertTrue(float(row["stopped_s"]) < begin <= end <= float(row["end_s"]))
      if row["loss_s"]:
        self.assertTrue(float(row["stopped_s"]) <= float(row["loss_s"]) <= begin)
        if row["recover_s"]:
          self.assertTrue(float(row["loss_s"]) < float(row["recover_s"]) <= end)
      for k in ("plan", "pcm", "actual"):
        self.assertTrue(0 <= int(row[f"negative_{k}_samples"]) <= round((end - begin) * 100) + 1)
    self.assertEqual(counts, Counter({k: int(r["restarts"]) for k, r in self.rows.items()}))

  def test_plan_does_not_establish_deceleration(self):
    row = next(r for r in self.departures if r["start"] == "900" and r["plant"] == "nominal" and
               r["source"] == "regionlets" and r["method"] == "recenter")
    self.assertEqual((row["loss"], row["loss_s"], row["restart_s"], row["recover_s"]), ("expired", "9.2", "10.15", "11.1"))
    self.assertEqual((row["negative_plan_samples"], row["negative_pcm_samples"], row["negative_actual_samples"]), ("85", "0", "0"))
    self.assertEqual((row["contact_ids"], row["contact_type"]), ("83", "side"))

  def test_nearly_passed_when_first_used(self):
    row = self.rows[15, 50, 165, "nominal", "regionlets", "either", 0]
    self.assertEqual((row["match_s"], row["chosen_s"], row["chosen_ticks"]), ("0.4", "8.8", "1"))
    self.assertTrue(0. < float(row["gap_m"]) < .011)
    self.assertEqual(row["contact"], "True")


class TestScreeningTables(unittest.TestCase):
  def test_complete_comparisons_against_unchanged_geometry(self):
    n = 0
    for src in ("public", "square", "faster", "controls"):
      saved = replay.keyed(replay.read("virtual_" + src))
      data = replay.keyed(replay.read("margin_" + src))
      expected = {(*k[:-2], name, 3) for k in saved if k[-2] == "recenter" for name in ("width_150", "width_180")}
      self.assertEqual(set(data), expected)
      self.assertEqual({int(r["run"]) for r in data.values()}, set(range(len(data))))
      n += len(data)
      checks = replay.TestMovingReplayEvidence()
      checks.rows = data
      checks.test_clock_and_first_contact_cutoff()
      for key, r in data.items():
        base = saved[*key[:-2], "recenter", 3]
        for k in ("initial_kph", "set_kph"):
          self.assertEqual(base[k], r[k])
        if base["alert_s"]:
          self.assertLessEqual(float(r["alert_s"]), float(base["alert_s"]))
    self.assertEqual(n, 128)

  def test_same_wider_band_has_opposite_outcomes(self):
    for src, detector, hits in (("public", "regionlets", ("True", "False")), ("faster", "faster", ("False", "True"))):
      key = (19, 900, 1058, "nominal", detector)
      old = replay.keyed(replay.read("virtual_" + src))[*key, "recenter", 3]
      wider = replay.keyed(replay.read("margin_" + src))[*key, "width_180", 3]
      self.assertEqual((old["contact"], wider["contact"]), hits)
    mid = replay.keyed(replay.read("margin_public"))[19, 900, 1058, "nominal", "regionlets", "width_150", 3]
    self.assertEqual((mid["impact_kph"], mid["contact"], mid["gps_contact"]), ("0.0", "True", "False"))

  def test_fewer_large_decelerations_can_hide_an_added_response(self):
    before = replay.keyed(replay.read("virtual_controls"))
    after = replay.keyed(replay.read("margin_controls"))
    for method, table, peaks in (("recenter", before, 4), ("width_150", after, 3), ("width_180", after, 3)):
      rows = [r for r in table.values() if r["method"] == method]
      self.assertEqual(sum(float(r["peak_decel"]) >= 2. for r in rows), peaks)
      self.assertFalse(any(r["stop_s"] for r in rows))
    key = (5, 113, 173, "nominal", "regionlets")
    self.assertEqual(float(before[*key, "recenter", 3]["peak_decel"]), 0.)
    self.assertGreater(float(after[*key, "width_180", 3]["peak_decel"]), 1.)
