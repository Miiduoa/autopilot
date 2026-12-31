"""Audit desktop SIL evidence against the design matrix with no compiled dependencies."""
import csv
from itertools import product
import math
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[3] / "docs/altis/research"
WINDOWS = {(15, 30, 165), (15, 40, 165), (15, 50, 165), (19, 155, 225), (19, 580, 740), (19, 900, 1058)}
REGULAR = (("stale", 0), ("integrated", 0), ("trend", 0), ("either", 0), ("either", 3), ("either", 12))
EARLY = (("far", 0), ("cross", 0), ("cross", 3))
SELECTED = {1: 130, 2: 63, 5: 113, 7: 56, 9: 349, 13: 6, 18: 114, 19: 810}
PLANTS = ("nominal", "slow")


def read(name):
  with (ROOT / (name + ".csv")).open(encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f))
  if not rows or any(None in row or None in row.values() for row in rows):
    raise ValueError(f"Missing entries in {name}")
  return rows


def keyed(rows):
  result = {}
  for row in rows:
    k = (*(int(row[col]) for col in ("seq", "start", "end")), row["plant"], row["source"], row["method"], int(row["hold"]))
    if k in result:
      raise ValueError(f"Duplicate comparison {k}")
    result[k] = row
  return result


def matrix(windows, sources, methods, blind):
  keys = {(*w, p, s, m, h) for w, p, s, (m, h) in product(windows, PLANTS, sources, methods)}
  if blind:
    keys.update((*w, p, "blind", "none", 0) for w, p in product(windows, PLANTS))
  return keys


class TestMovingReplayEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.regular = keyed(read("moving_public_replay"))
    cls.early = keyed(read("early_public_replay"))
    cls.controls = keyed(read("moving_controls"))
    cls.rows = cls.regular | cls.early | cls.controls

  def test_paired_grid_and_shared_inputs(self):
    sources = ("labels", "regionlets")
    self.assertEqual(set(self.regular), matrix(WINDOWS, sources, REGULAR, True))
    self.assertEqual(set(self.early), matrix(WINDOWS, sources, EARLY, False))
    segments = {(k, t, t + 60) for k, t in SELECTED.items()}
    self.assertEqual(set(self.controls), matrix(segments, ("regionlets",), (("either", 0), ("cross", 0), ("cross", 3)), True))
    self.assertEqual(len(self.rows), 292)
    for data, count in ((self.regular, 138), (self.early, 64), (self.controls, 52)):
      groups = {}
      for row in data.values():
        # Each simulation has the same horizon, plant and outputs for all aliases.
        signature = {k: v for k, v in row.items() if k not in ("source", "method", "hold", "run")}
        self.assertEqual(groups.setdefault(int(row["run"]), signature), signature)
      self.assertEqual(set(groups), set(range(count)))

  def test_clock_and_first_contact_cutoff(self):
    initial = {}
    for (seq, start, end, _, source, _, _), r in self.rows.items():
      horizon = (end - start) * .1
      finish = float(r["end_s"])
      self.assertTrue(0. < finish <= horizon + 1e-8)
      self.assertEqual(initial.setdefault((seq, start), r["initial_kph"]), r["initial_kph"])
      self.assertEqual(int(r["set_kph"]), max(30, round(float(r["initial_kph"]))))
      self.assertAlmostEqual(float(r["end_front"]) - float(r["advanced_m"]), 1.50, places=4)
      self.assertLessEqual(abs((int(r["frames_scored"]) - 1) * .1 - finish), .10001)
      self.assertLessEqual(int(r["frames_scored"]), 1 + end - start)
      for k in ("max_path_x_m", "max_path_z_error_m", "advanced_m", "peak_decel"):
        self.assertTrue(0. <= float(r[k]) < math.inf)
      self.assertTrue(0. <= float(r["max_heading_deg"]) <= 5.)
      for k in ("alert_s", "wait_s", "restart_s", "stop_s"):
        self.assertTrue(not r[k] or 0. <= float(r[k]) <= finish)
      if r["alert_s"]:
        self.assertGreaterEqual(float(r["alert_s"]), .2)
        self.assertAlmostEqual(10. * float(r["alert_s"]), round(10. * float(r["alert_s"])))
      if r["wait_s"]:
        self.assertGreaterEqual(float(r["wait_s"]), float(r["alert_s"]))
      self.assertEqual(bool(r["wait_s"]), int(r["waiting_ticks"]) > 0)
      total_ticks = int(r["waiting_ticks"]) + int(r["passed_ticks"])
      self.assertTrue(0 <= total_ticks <= math.floor(20 * finish + .0002) + 1)
      if source == "blind":
        self.assertEqual(total_ticks, 0)
      self.assertEqual(bool(r["restart_s"]), int(r["restarts"]) > 0)
      self.assertTrue(0 <= int(r["occupied_restarts"]) <= int(r["restarts"]))
      if r["restart_s"]:
        self.assertGreater(float(r["restart_s"]), float(r["stop_s"]))
      for prefix in ("", "gps_"):
        collision = r[prefix + "contact"] == "True"
        self.assertIn(r[prefix + "contact"], ("True", "False"))
        self.assertEqual(bool(r[prefix + "impact_kph"]), collision)
        self.assertEqual(bool(r[prefix + "contact_s"]), collision)
        if collision:
          self.assertTrue(0 <= float(r[prefix + "impact_kph"]) <= float(r["set_kph"]) + 5.)
          self.assertTrue(0 <= float(r[prefix + "contact_s"]) <= horizon + 1e-8)
      if r["contact"] == "True":
        self.assertEqual(r["end_s"], r["contact_s"])
        self.assertEqual(r["terminal_stop"], "")
        self.assertIn(r["contact_type"], ("front", "side", "overlap", "corner", "rear"))
      else:
        self.assertAlmostEqual(finish, horizon)
        self.assertIn(r["terminal_stop"], ("True", "False"))

  def test_selected_windows(self):
    rows = read("moving_selection")
    self.assertEqual(len(rows), 21)
    self.assertEqual({int(r["seq"]) for r in rows}, set(range(21)))
    self.assertEqual({int(r["seq"]): int(r["start"]) for r in rows if r["start"]}, SELECTED)
    for row in rows:
      self.assertEqual(bool(row["start"]), int(row["cross_frames"]) > 0)
      self.assertTrue(0 <= int(row["either_frames"]) <= int(row["cross_frames"]) <= 43)
      if row["start"]:
        self.assertGreater(int(row["eligible"]), 0)

  def test_distant_hazards_and_response_cost(self):
    selected = {int(r["seq"]): r for r in read("moving_selection") if r["start"]}
    self.assertEqual({k: int(r["distant_people"]) for k, r in selected.items() if int(r["distant_people"])}, {19: 5})
    self.assertEqual({k: int(r["distant_other"]) for k, r in selected.items() if int(r["distant_other"])}, {2: 4, 5: 61, 18: 61})
    a = [r for k, r in self.controls.items() if k[-2:] == ("cross", 0)]
    b = [r for k, r in self.controls.items() if k[-2:] == ("cross", 3)]
    self.assertEqual([sum(float(r["peak_decel"]) > 1. for r in arm) for arm in (a, b)], [0, 9])
    self.assertTrue(all(r["wait_s"] and not r["stop_s"] for r in a + b))

  def test_paired_pose_disagreement(self):
    group = [r for k, r in self.regular.items() if k[-3:] == ("regionlets", "either", 0)]
    self.assertEqual(len(group), 12)
    self.assertEqual([sum(r[col] == "True" for r in group) for col in ("contact", "gps_contact")], [6, 6])
    self.assertEqual({(r["seq"], r["start"], r["plant"]) for r in group if r["contact"] != r["gps_contact"]},
                     {("15", "30", "nominal"), ("15", "40", "nominal")})

  def test_speed_and_pose_counterexamples(self):
    key = (15, 30, 165, "nominal", "labels")
    short = self.regular[*key, "either", 0]
    far = self.early[*key, "far", 0]
    cross = self.early[*key, "cross", 0]
    self.assertEqual((far["contact"], far["gps_contact"]), ("True", "False"))
    self.assertEqual((short["contact_id"], cross["contact_id"], cross["contact_type"]), ("5", "8", "side"))
    self.assertGreater(float(short["impact_kph"]), float(cross["impact_kph"]))
    self.assertGreater(float(cross["impact_kph"]), 0.)
    sequence = self.regular[15, 50, 165, "nominal", "regionlets", "either", 0]
    self.assertLess(float(sequence["restart_s"]), float(sequence["contact_s"]))

  def test_hold_can_trade_an_impact_for_an_occupied_restart(self):
    key = (19, 900, 1058)
    normal, slow = [self.early[*key, plant, "regionlets", "cross", 3] for plant in PLANTS]
    self.assertEqual((normal["contact"], normal["restarts"], normal["occupied_restarts"]), ("False", "2", "1"))
    self.assertEqual((slow["contact"], slow["contact_type"], slow["contact_id"]), ("True", "side", "86"))
    self.assertGreater(float(slow["impact_kph"]), 0.)
    self.assertEqual(self.early[*key, "nominal", "regionlets", "cross", 0]["contact"], "True")

  def test_extra_alert_partition(self):
    context = read("moving_extra")
    self.assertEqual(len(context), 126)
    refs = {(r["seq"], r["method"]): r for name in ("moving", "early")
            for r in read(name + "_public_policies") if r["source"] == "regionlets" and r["hold"] == "0"}
    self.assertEqual({(r["seq"], r["method"]) for r in context}, refs.keys() - {(str(i), "now") for i in range(21)}
                     - {(str(i), "gps") for i in range(21)})
    for r in context:
      reference = refs[r["seq"], r["method"]]
      self.assertEqual(sum(int(v) for k, v in r.items() if k.startswith("part_")), int(r["extra"]))
      for k in r.keys() & reference.keys():
        self.assertEqual(r[k], reference[k])
