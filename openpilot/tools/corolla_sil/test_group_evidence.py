"""Check committed crossing evidence with the Python standard library only."""
import csv
from itertools import product
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[3] / "docs" / "altis" / "research"
PLANTS = ("nominal", "slow")
METHODS = ("nearest", "tracks", "projected")
SCENES = (
  "empty", "one", "empty_phantom", "opposite", "following", "standing", "brief_gap", "long_gap", "lost_standing",
  "lost_moving", "lost_phantom", "curb", "curb_bias", "second_wave", "early_reveal", "late_reveal", "at_line",
  "miss", "phantom", "edge", "edge_bias", "swap_32", "swap_33", "swap_33_early", "swap_33_late", "parallel_swap",
  "first_lost_standing", "first_lost_moving",
)
SINGLE = ("ignored", "predict")
OBSERVATIONS = ("open", "hidden_3500")
DELAYS = ("150", "350")


def load(name, keys=("scene", "plant", "method")):
  with (ROOT / f"{name}.csv").open(encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f))
  by_key = {tuple(row[key] for key in keys): row for row in rows}
  if len(by_key) != len(rows) or any(None in row or None in row.values() for row in rows):
    raise ValueError(name)
  return by_key


class TestEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.groups = load("groups")
    cls.extended = load("groups_extended")
    cls.scooter = load("scooter", ("scooter_kph", "scene", "plant", "method"))
    cls.view = load("scooter_view", ("scene", "plant", "method", "fov_deg", "delay_ms"))
    cls.window = load("scooter_horizon", ("scene", "plant", "delay_ms", "horizon_s", "phantom"))

  def test_dimensions_and_censoring(self):
    self.assertEqual(set(self.groups), set(product(SCENES, PLANTS, METHODS)))
    self.assertEqual(set(self.extended), set(product(("second_wave", "phantom", "early_reveal", "parallel_late"), PLANTS, METHODS)))
    for table in (self.groups, self.extended, self.scooter, self.view, self.window):
      for key, row in table.items():
        with self.subTest(key=key):
          if row["contact_s"]:
            self.assertTrue(row["contact_type"] and row["impact_kph"])
            self.assertFalse(row["terminal_stop"] or row["cleared_zone"])
            for k, val in row.items():
              if k.endswith("_s") and val and k not in ("center_s", "enters_s", "leaves_s", "horizon_s"):
                self.assertLessEqual(float(val), float(row["contact_s"]))
          else:
            self.assertFalse(row["contact_type"] or row["impact_kph"])
            self.assertIn(row["terminal_stop"], ("True", "False"))
            self.assertIn(row["cleared_zone"], ("True", "False"))
          if row["restart_s"]:
            self.assertLess(float(row["stop_s"]), float(row["restart_s"]))

  def test_tradeoffs(self):
    vacant = {"long_gap", "lost_moving", "lost_phantom", "curb_bias", "first_lost_moving"}
    for method, counts in zip(METHODS, ((22, 28, 6, 2), (14, 17, 22, 10), (12, 19, 22, 8)), strict=True):
      rows = [r for r in self.groups.values() if r["method"] == method]
      stops = [r for r in rows if r["terminal_stop"] == "True"]
      self.assertEqual((sum(bool(r["contact_s"]) for r in rows), sum(r["cleared_zone"] == "True" for r in rows),
                        len(stops), sum(r["scene"] in vacant for r in stops)), counts)
      for r in rows:
        if r["contact_s"]:
          self.assertLess(float(r["restart_s"]), float(r["contact_s"]))
    for plant in PLANTS:
      self.assertFalse(self.groups["swap_32", plant, "tracks"]["contact_s"])
      self.assertTrue(self.groups["swap_33", plant, "tracks"]["contact_s"])
      self.assertFalse(self.groups["swap_33", plant, "projected"]["contact_s"])
      self.assertTrue(self.groups["swap_33_early", plant, "projected"]["contact_s"])

  def test_prior_single_person_and_empty_trajectories(self):
    old = load("yield")
    for plant, method in product(PLANTS, METHODS):
      for new, previous in (("one", "pedestrian"), ("empty", "empty"), ("empty_phantom", "phantom")):
        a, b = self.groups[new, plant, method], old[previous, plant, "predict"]
        for field in a.keys() & b.keys() - {"scene", "method"}:
          self.assertEqual(a[field], b[field], (new, plant, method, field))
        self.assertEqual(a["a_delivery_s"], b["delivery_s"])
        self.assertEqual(a["first_hold_s"], b["flag_s"])

  def test_paired_ambiguity_and_early_motion(self):
    for plant, method in product(PLANTS, METHODS):
      for names in (("one", "miss", "empty_phantom"), ("lost_standing", "lost_moving", "lost_phantom"),
                    ("second_wave", "phantom"), ("first_lost_standing", "first_lost_moving")):
        for field in ("first_hold_s", "changed_s", "stop_s", "restart_s", "first_stop_gap_m", "crossing_s", "crossing_kph"):
          self.assertEqual(len({self.groups[name, plant, method][field] for name in names}), 1, (plant, method, names, field))
      for name, actor in (("lost_standing", "B"), ("first_lost_standing", "A")):
        row = self.groups[name, plant, method]
        self.assertEqual(row["contact_actor"], actor if method == "nearest" else "")
        self.assertEqual(float(row[actor.lower() + "_move_m"]) > 0., method == "nearest")
        self.assertEqual(bool(row[actor.lower() + "_command_s"]), method == "nearest")
      self.assertEqual(self.groups["lost_moving", plant, method]["terminal_stop"], str(method != "nearest"))

  def test_extended_and_new_gap(self):
    for key, row in self.extended.items():
      if key[0] == "parallel_late":
        self.assertEqual(row["contact_actor"], "" if key[2] == "tracks" else "A")
        self.assertEqual(row["terminal_stop"] == "True", key[2] == "tracks")
      else:
        for field in row.keys() - {"peak_decel", "terminal_stop", "cleared_zone"}:
          self.assertEqual(row[field], self.groups[key][field], (key, field))
        self.assertEqual(row["cleared_zone"], "True")

  def test_gap_grid(self):
    data = load("group_sweep", ("case", "x_cm", "new_y_cm", "method"))
    self.assertEqual(set(data), set(product(("swap_33", "parallel_swap"), ("0", "25", "32", "33", "40", "50"), ("-20", "0", "20"), METHODS)))
    for (case, x, y, method), row in data.items():
      self.assertEqual(row["tested"], "26")
      gaps = [int(g) for g in row["released_gaps_ms"].split("|") if g]
      self.assertEqual(sorted(set(gaps)), gaps)
      self.assertTrue(set(gaps).issubset(range(50, 1301, 50)))
      self.assertEqual(len(gaps), int(row["released"]))
      if x == "33" and y == "0":
        values = {"nearest": 26, "tracks": 7, "projected": 2} if case == "swap_33" else {"nearest": 26, "tracks": 10, "projected": 25}
        self.assertEqual(len(gaps), values[method])

  def test_scooter_reference_and_view(self):
    speeds = ("20.0", "35.0", "50.0")
    self.assertEqual(set(self.scooter), set(product(speeds, ("open", "van", "hidden_3500", "hidden_5000"), PLANTS, SINGLE)))
    self.assertEqual(set(self.view), set(product(OBSERVATIONS, PLANTS, SINGLE, ("120", "130", "150"), DELAYS)))
    for (name, plant, method, angle, delay), row in self.view.items():
      ref = self.scooter["50.0", name, plant, method]
      if (angle, delay) == ("120", "150") or method == "ignored":
        self.assertEqual({k: row[k] for k in ref}, ref)
      if row["delivery_s"]:
        self.assertAlmostEqual(float(row["delivery_s"]) - float(row["capture_s"]), int(delay) / 1000.)
    for (speed, _, _, method), row in self.scooter.items():
      if row["separation_s"]:
        self.assertEqual(row["cleared_zone"], "True")
        self.assertGreater(float(row["separation_s"]), 0.)
      if speed == "50.0" or method == "ignored":
        self.assertFalse(row["delivery_s"])
        self.assertEqual(row["contact_type"], "side")

  def test_scooter_delay_and_false_stops(self):
    slow = self.view["hidden_3500", "nominal", "predict", "150", "350"]
    fast = self.view["hidden_3500", "nominal", "predict", "150", "150"]
    self.assertEqual(slow["capture_s"], fast["capture_s"])
    self.assertEqual(slow["contact_type"], "front")
    self.assertLess(float(fast["first_stop_gap_m"]), 0.)
    self.assertEqual(fast["cleared_zone"], "True")
    for (name, plant, _, horizon, ghost), r in self.window.items():
      self.assertEqual(bool(r["contact_s"]), horizon == "4.0" and ghost == "False")
      self.assertEqual(bool(r["stop_s"]), horizon == "6.0" and (plant == "slow" or name == "early_only"))
      if horizon == "6.0":
        self.assertEqual(r["terminal_stop"], str(name == "early_only"))
        self.assertGreater(float(r["max_speed_loss_kph"]), 9.)

  def test_prediction_horizon_and_false_detections(self):
    self.assertEqual(set(self.window), set(product(("open", "early_only"), PLANTS, DELAYS, ("4.0", "6.0"), ("False", "True"))))
    for (name, plant, delay, horizon, ghost), row in self.window.items():
      if ghost == "True":
        self.assertFalse(row["actor"] or row["contact_s"])
        continue
      if name == "open" and horizon == "4.0":
        ref = self.view["open", plant, "predict", "130", delay]
        self.assertEqual({k: ref[k] for k in row if k in ref}, {k: row[k] for k in row if k in ref})
      twin = self.window[name, plant, delay, horizon, "True"]
      for field in ("delivery_s", "first_gap_s", "changed_s", "command_s", "decel_s", "stop_s", "crossing_s", "crossing_kph"):
        self.assertEqual(row[field], twin[field], field)


if __name__ == "__main__":
  unittest.main()
