"""Cross-check published tables without a compiled simulator or any third-party dependencies."""
import csv
import math
import unittest
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3] / "docs" / "altis" / "research"
RED = ("red", "unseen_red", "late_red", "wrong_green", "line_far")
GREEN = ("green", "wrong_red_loss", "no_fix", "lost_fix", "late_loss", "recovered", "wrong_route", "wrong_arrow", "both_wrong")
TURNS = ("left", "right")
PLANTS = ("nominal", "slow")
POLICIES = ("remember", "confirm", "pace")
BASE = ("case", "intended", "plant")


def load(name, fields):
  with (ROOT / (name + ".csv")).open(encoding="utf-8", newline="") as stream:
    rows = list(csv.DictReader(stream))
  index = {tuple(row[field] for field in fields): row for row in rows}
  if len(index) != len(rows) or any(None in row or None in row.values() for row in rows):
    raise ValueError(f"Duplicate keys or incomplete rows in {name}")
  return index


class TestJunctionEvidence(unittest.TestCase):
  def setUp(self):
    self.results = load("junction", BASE + ("policy",))

  def test_outcomes_match_independent_labels(self):
    self.assertEqual(set(self.results), set(product(RED + GREEN, TURNS, PLANTS, POLICIES)))
    for (name, side, _, _), row in self.results.items():
      crossing = row["crossing_s"]
      self.assertEqual(bool(crossing), bool(row["crossing_kph"]))
      self.assertEqual(bool(row["first_stop_s"]), bool(row["first_gap_m"]))
      self.assertEqual(float(row["green_at_s"]), 10. if name in RED else 0.)
      self.assertEqual(row["red_entry"], str(bool(crossing) and name in RED and float(crossing) < 10.))
      self.assertEqual(row["wrong_path"], str(bool(crossing) and side != row["last_turn"]))
      if not crossing:
        self.assertEqual(row["reached_exit_station"], "False")
        self.assertFalse(row["current_at_line"])

  def test_matched_observations(self):
    for side, plant, policy in product(TURNS, PLANTS, POLICIES):
      observed = self.results["green", side, plant, policy]
      false_green = self.results["wrong_green", side, plant, policy]
      wrong_turn = self.results["both_wrong", "left" if side == "right" else "right", plant, policy]
      for field in observed.keys() - {"case", "green_at_s", "red_entry"}:
        self.assertEqual(observed[field], false_green[field], field)
      for field in ("last_turn", "current_at_line", "crossing_s", "crossing_kph", "bend_kph", "waiting_s", "peak_decel_before_line"):
        self.assertEqual(observed[field], wrong_turn[field], field)

  def test_first_phase_replays_and_contact_counts(self):
    rows = load("junction_conflicts", BASE + ("policy", "actor"))
    self.assertEqual(set(rows), set(product(RED, TURNS, PLANTS, POLICIES, ("person", "car"))))
    for key, row in rows.items():
      full = self.results[key[:-1]]
      for field in ("crossing_s", "crossing_kph"):
        self.assertEqual(row["red_" + field], full[field] if full["red_entry"] == "True" else "")
      # Independently count the center times from the recorded overlap
      # endpoints. Tolerate only CSV rounding at the time boundaries.
      half = 1. if key[-1] == "person" else .3858
      hits = []
      if row["near_s"]:
        a, b = float(row["near_s"]), float(row["last_overlap_s"])
        self.assertLessEqual(a, b)
        hits = [n / 4 for n in range(8, 36) if a - half <= n / 4 <= b + half]
      self.assertEqual(int(row["contacts"]), len(hits), key)
      self.assertTrue(0 <= int(row["stationary_contacts"]) <= len(hits))
      if hits:
        self.assertEqual(full["red_entry"], "True")
        self.assertEqual(float(row["first_center_s"]), hits[0])
        self.assertEqual(float(row["last_center_s"]), hits[-1])
        self.assertAlmostEqual(float(row["earliest_contact_s"]), max(float(row["near_s"]), hits[0] - half), delta=.0001)
        self.assertTrue(0. <= float(row["min_ego_kph"]) <= float(row["max_ego_kph"]))
      else:
        self.assertFalse(row["earliest_contact_s"] or row["first_center_s"] or row["last_center_s"] or row["min_ego_kph"] or row["max_ego_kph"])

  def test_maneuver_distance_and_unbiased_reference(self):
    rows = load("junction_distance", BASE + ("east_error_m", "north_error_m"))
    offsets = (("0.0", "0.0"), ("-1.0", "0.0"), ("-0.5", "0.0"), ("0.5", "0.0"), ("1.0", "0.0"),
               ("0.0", "3.0"), ("0.0", "6.0"), ("0.0", "10.0"), ("-0.5", "6.0"))
    self.assertEqual(set(rows), {(*base, *offset) for base in product(("green", "red"), TURNS, PLANTS) for offset in offsets})
    for (name, side, plant, dx, dy), row in rows.items():
      full = self.results[name, side, plant, "pace"]
      travel = float(row["travel_m"])
      self.assertLess(travel, 36.)
      self.assertAlmostEqual(float(row["reported_m"]), 44. - math.hypot(travel + float(dx), float(dy)), delta=.0002)
      self.assertAlmostEqual(float(row["projected_m"]), 44. - travel - float(dx), delta=.0002)
      for method, distance in (("nav", "reported_m"), ("projection", "projected_m")):
        self.assertAlmostEqual(float(row[method + "_error_m"]), travel + float(row[distance]) - 44., delta=.0002)
        if float(dx) == float(dy) == 0.:
          self.assertAlmostEqual(float(row[method + "_margin_m"]), float(full["preview_m"]), delta=.0002)
          self.assertAlmostEqual(float(row[method + "_delayed_m"]), float(full["extra_delay_m"]), delta=.0002)


if __name__ == "__main__":
  unittest.main()
