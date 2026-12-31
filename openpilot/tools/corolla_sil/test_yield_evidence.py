"""Check the recorded comparison tables with the Python standard library alone."""
import csv
from itertools import product
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[3] / "docs" / "altis" / "research"
PLANTS = ("nominal", "slow")
METHODS = ("ignored", "inside", "predict")
SCENES = (
  "empty", "pedestrian", "vehicle", "wrong_green_person", "wrong_green_car", "blocked_person", "blocked_car", "late_delivery",
  "brief_loss", "miss", "phantom", "curb", "curb_bias", "standing", "standing_lost", "early_person", "early_car", "other_side",
  "late_person", "late_car", "line_far_person", "line_far_car", "normal_red", "after_green", "hidden_person", "hidden_car",
  "at_line_person", "at_line_car",
)


def load(name, fields):
  with (ROOT / (name + ".csv")).open(encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f))
  table = {tuple(r[field] for field in fields): r for r in rows}
  if len(rows) != len(table) or any(None in r or None in r.values() for r in rows):
    raise ValueError(name)
  return table


class TestYieldEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.main = load("yield", ("scene", "plant", "method"))
    cls.original = load("junction", ("case", "plant", "intended", "policy"))

  def test_trajectory_and_event_order(self):
    self.assertEqual(set(self.main), set(product(SCENES, PLANTS, METHODS)))
    for (name, plant, method), row in self.main.items():
      if method == "ignored":
        old = self.original[row["lamp"], plant, "right", "pace"]
        for field in ("crossing_s", "crossing_kph", "red_entry"):
          self.assertEqual(row[field], old[field])
      times = [float(row[k]) for k in ("capture_s", "delivery_s", "flag_s", "yield_s", "changed_s") if row[k]]
      self.assertEqual(times, sorted(times))
      if row["delivery_s"]:
        lag = .35 if name == "late_delivery" else .15
        self.assertAlmostEqual(float(row["delivery_s"]) - float(row["capture_s"]), lag)
      for k in ("command_s", "decel_s"):
        if row[k]:
          self.assertGreaterEqual(float(row[k]), float(row["changed_s"]))
          other = self.main[name, plant, "ignored"]["contact_s"]
          if other:
            self.assertLessEqual(float(row[k]), float(other))
      if row["contact_s"]:
        self.assertTrue(row["impact_kph"] and row["contact_type"])
        self.assertFalse(row["terminal_stop"] or row["cleared_zone"])
        for k, value in row.items():
          if k.endswith("_s") and k != "center_s" and value:
            self.assertLessEqual(float(value), float(row["contact_s"]))
      else:
        self.assertFalse(row["contact_type"] or row["impact_kph"])
        self.assertIn(row["terminal_stop"], ("True", "False"))
        self.assertIn(row["cleared_zone"], ("True", "False"))

  def test_matching_inputs_and_independent_true_light(self):
    for plant, method in product(PLANTS, METHODS):
      for actor, case in (("pedestrian", "wrong_green_person"), ("vehicle", "wrong_green_car")):
        a, b = (self.main[name, plant, method] for name in (actor, case))
        for field in a.keys() - {"scene", "lamp", "red_entry"}:
          self.assertEqual(a[field], b[field], field)
        self.assertEqual(a["red_entry"], "False")
        self.assertEqual(b["red_entry"], str(float(b["crossing_s"]) < 10.))
        if method == "predict":
          self.assertTrue(10. < float(b["crossing_s"]) < 13.)
      for a, b in (("empty", "miss"), ("pedestrian", "phantom")):
        for field in ("delivery_s", "yield_s", "changed_s", "command_s", "crossing_s", "crossing_kph", "max_speed_loss_kph"):
          self.assertEqual(self.main[a, plant, method][field], self.main[b, plant, method][field])

  def test_extension_preserves_prefix(self):
    rows = load("yield_extended", ("scene", "plant", "method"))
    self.assertEqual(set(rows), set(product(("standing", "standing_lost", "curb_bias", "after_green"), PLANTS, METHODS)))
    for key, row in rows.items():
      old = self.main[key]
      for k, value in old.items():
        if k not in ("terminal_stop", "cleared_zone", "peak_decel", "max_speed_loss_kph") and (value or not k.endswith("_s")):
          if k == "crossing_kph" and not old["crossing_s"]:
            continue
          self.assertEqual(value, row[k], (key, k))
        if k.endswith("_s") and not value and row[k]:
          self.assertGreater(float(row[k]), 19.99)

  def test_view_screen_against_previous_contacts(self):
    old = load("junction_conflicts", ("case", "plant", "intended", "policy", "actor"))
    rows = load("yield_view", ("plant", "actor", "fov_deg", "van", "delay_ms", "method"))
    self.assertEqual(set(rows), set(product(PLANTS, ("person", "car"), ("60", "90", "120"), ("False", "True"), ("150", "350"), METHODS[1:])))
    for (plant, actor, angle, van, delay, method), row in rows.items():
      contacts = old["wrong_green", plant, "right", "pace", actor]["contacts"]
      self.assertEqual(row["contacts_without_response"], contacts)
      self.assertTrue(0 <= int(row["request_before"]) <= int(row["flag_before"]) <= int(row["seen_before"]) <= int(contacts))
      self.assertLessEqual(int(row["requests_without_baseline_contact"]), 28 - int(contacts))
      if angle == "120" and (delay == "150" or (actor == "car" and van == "True")):
        name = ("pedestrian" if actor == "person" else "vehicle") if van == "False" else "blocked_" + actor
        if delay == "350":
          name = "late_delivery"
        self.assertEqual(row["center_575_request_s"], self.main[name, plant, method]["yield_s"])

  def test_feedback_reproduces_original_limits(self):
    rows = load("junction_feedback", ("case", "plant", "intended", "delay_s", "bias_m"))
    self.assertEqual(set(rows), set(product(("green", "red"), PLANTS, ("left", "right"), ("0.0", "0.12", "0.32"), ("", "0.0", "-0.4", "0.4"))))
    for (case, plant, direction, delay, bias), row in rows.items():
      self.assertEqual(row["reached_exit_station"], "True")
      self.assertEqual(row["feedback"], str(bool(bias)))
      if not bias and delay != "0.0":
        old = self.original[case, plant, direction, "pace"]
        self.assertEqual(row["margin_m"], old["preview_m" if delay == "0.12" else "extra_delay_m"])


if __name__ == "__main__":
  unittest.main()
