"""Audit paired desktop comparisons without a model, underlying images or a vehicle."""
import math
import unittest

from openpilot.tools.corolla_sil import test_moving_replay_evidence as replay

METHODS = (("recenter", 3), ("combine", 3))


def check_table(checks: unittest.TestCase, name: str) -> dict:
  controls = name == "controls"
  ref = replay.keyed(replay.read("moving_controls" if controls else "early_" + name + "_replay"))
  rows = replay.keyed(replay.read("virtual_" + name))
  sources = ("regionlets",) if controls else ("regionlets", "labels") if name == "public" else (name,)
  windows = {(k, i, i + 60) for k, i in replay.SELECTED.items()} if controls else replay.WINDOWS
  checks.assertEqual(set(rows), replay.matrix(windows, sources, METHODS, False))
  checks.assertEqual({int(r["run"]) for r in rows.values()}, set(range(len(rows))))
  clock = replay.TestMovingReplayEvidence()
  clock.rows = rows
  clock.test_clock_and_first_contact_cutoff()
  for key, row in rows.items():
    base = ref[*key[:-2], "cross", 3]
    for k in ("initial_kph", "set_kph"):
      checks.assertEqual(base[k], row[k])
    changed = [int(row[k]) for k in ("reference_only", "virtual_only", "nearer", "farther")]
    checks.assertGreaterEqual(min(changed), 0)
    checks.assertLessEqual(sum(changed[1:]), int(row["waiting_ticks"]))
    for k in ("first_change_s", "lateral_m", "forward_delta_m", "heading_deg"):
      checks.assertEqual(bool(row[k]), any(changed))
    if any(changed):
      first = float(row["first_change_s"])
      checks.assertGreaterEqual(first, .20)
      checks.assertAlmostEqual(first * 20., round(first * 20.))
      checks.assertLessEqual(first, min(float(row["end_s"]), float(base["end_s"])))
      checks.assertLessEqual(sum(changed), 1 + math.floor(20 * (float(row["end_s"]) - first) + .0002))
      for k, limit in (("lateral_m", "max_path_x_m"), ("forward_delta_m", "max_path_z_error_m"), ("heading_deg", "max_heading_deg")):
        checks.assertLessEqual(abs(float(row[k])), float(row[limit]))
    else:
      # An alert may have been discarded behind the car. Without a change
      # in a usable bound, trajectory and contact outcomes should be identical.
      for k in base.keys() - {"run", "method", "alert_s", "passed_ticks"}:
        checks.assertEqual(row[k], base[k], (key, k))
  return rows


class TestVirtualEvidence(unittest.TestCase):
  def test_public(self):
    self.assertEqual(len(check_table(self, "public")), 48)

  def test_selected_controls(self):
    rows = check_table(self, "controls")
    ref = replay.keyed(replay.read("moving_controls"))
    peaks = [sum(float(r["peak_decel"]) >= 2. for key, r in table.items() if key[-2:] == (method, 3))
             for table, method in ((ref, "cross"), (rows, "recenter"), (rows, "combine"))]
    self.assertEqual(peaks, [3, 4, 6])

  def test_restarts_are_not_a_proxy_for_safety(self):
    ref = replay.keyed(replay.read("early_public_replay"))
    rows = replay.keyed(replay.read("virtual_public"))
    key = 19, 900, 1058, "nominal", "regionlets"
    recorded = ref[*key, "cross", 3]
    self.assertEqual((recorded["occupied_restarts"], recorded["contact"]), ("1", "False"))
    for method, hold in METHODS:
      row = rows[*key, method, hold]
      self.assertEqual((row["occupied_restarts"], row["contact_id"], row["gps_contact"]), ("0", "83", "True"))
      self.assertLess(float(row["restart_s"]), float(row["contact_s"]))
      self.assertGreater(float(row["impact_kph"]), 10.)


class TestRestartEvidence(unittest.TestCase):
  def test_extended_hold_only_after_stopping(self):
    for source in ("public", "square", "faster", "controls"):
      base = replay.keyed(replay.read("virtual_" + source))
      rows = replay.keyed(replay.read("restart_" + source))
      expected = {(*k[:-2], "restart", 12) for k in base if k[-2] == "recenter"}
      self.assertEqual(set(rows), expected)
      self.assertEqual({int(r["run"]) for r in rows.values()}, set(range(len(expected))))
      checks = replay.TestMovingReplayEvidence()
      checks.rows = rows
      checks.test_clock_and_first_contact_cutoff()
      for key, row in rows.items():
        before = base[*key[:-2], "recenter", 3]
        for field in ("initial_kph", "set_kph", "alert_s", "wait_s", "stop_s", "stop_front_m"):
          self.assertEqual(row[field], before[field], (key, field))
        if not before["stop_s"]:
          # A later GPS re-score could include a stop beyond primary contact.
          for field in row.keys() - {"run", "method", "hold", "gps_contact", "gps_contact_s", "gps_impact_kph"}:
            self.assertEqual(row[field], before[field], (key, field))
        if row["restart_s"] and before["restart_s"]:
          self.assertGreaterEqual(float(row["restart_s"]), float(before["restart_s"]))

  def test_opposite_effects_on_the_same_approach(self):
    # With a different detector the same wait trades one approach's contact
    # for another's. Stopped overlaps count, and changing the pose source matters.
    for src, detector, hits in (("public", "regionlets", ("True", "False")), ("faster", "faster", ("False", "True"))):
      before = replay.keyed(replay.read("virtual_" + src))
      after = replay.keyed(replay.read("restart_" + src))
      key = (19, 900, 1058, "nominal", detector)
      a = before[*key, "recenter", 3]
      b = after[*key, "restart", 12]
      self.assertEqual((a["contact"], b["contact"]), hits)
      self.assertAlmostEqual(float(b["restart_s"]) - float(a["restart_s"]), .9)
    stopped = replay.keyed(replay.read("restart_faster"))[19, 900, 1058, "slow", "faster", "restart", 12]
    self.assertEqual((stopped["contact"], stopped["gps_contact"]), ("True", "False"))
    self.assertEqual(float(stopped["impact_kph"]), 0.)
