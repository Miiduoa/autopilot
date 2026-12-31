"""Clock alignment, causal following and frozen paired rear evidence."""
from collections import Counter
import unittest

import numpy as np

from openpilot.tools.corolla_sil import inward_tail as study, inward_tail_driver as rear
from openpilot.tools.corolla_sil.test_moving_replay_evidence import ROOT, read


def history(lead, gap=.012):
  v = np.asarray(lead, dtype=float)
  w = np.ones(len(v))
  return v, w, gap+study.driver.distance(v)-study.driver.distance(w)


class TestWindows(unittest.TestCase):
  def test_common_prefix_contact(self):
    before = history([0.]*6, .005)
    row = rear.window((before, before), .01, (.05, .05))
    self.assertEqual(row["event"], "early")
    self.assertAlmostEqual(row["pre_time_s"], .005)
    self.assertIsNone(row["change_m"])
    self.assertNotIn("paired_end_s", row)

  def test_fractional_endpoint(self):
    clear = history([1.]*6)
    closing = history([1., 1., 0., 0., 0., 0.])
    for order, ends, label in (((clear, closing), (.025, .05), "guard"), ((closing, clear), (.05, .025), "spread")):
      row = rear.window(order, .01, ends)
      self.assertEqual(row["event"], "clear")
      self.assertAlmostEqual(row["paired_end_s"], .025)
      self.assertAlmostEqual(row[label+"_min_m"], .002)
      self.assertAlmostEqual(row[label+"_end_m"], .002)
      self.assertEqual(row["longer"], label)
      self.assertAlmostEqual(row["full_time_s"], .027)
      self.assertAlmostEqual(row["full_kph"], 3.6)
    now = rear.window((clear, closing), .01, (.027, .05))
    self.assertEqual(now["event"], "guard")
    self.assertAlmostEqual(now["guard_hit_s"], .027)
    self.assertNotIn("longer", now)

  def test_two_rear_hits(self):
    a = history([1., 1., 1., 0., 0., 0.])
    b = history([1., 1., 0., 0., 0., 0.])
    row = rear.window((a, b), .01, (.05, .05))
    self.assertEqual(row["event"], "both")
    self.assertAlmostEqual(row["paired_end_s"], .027)
    self.assertAlmostEqual(row["guard_hit_s"], .027)
    self.assertAlmostEqual(row["spread_hit_s"], .037)
    self.assertAlmostEqual(row["spread_min_m"], .00955)
    self.assertAlmostEqual(row["spread_end_m"], .00955)
    self.assertAlmostEqual(row["loss_m"], .00955)
    rev = rear.window((b, a), .01, (.05, .05))
    self.assertAlmostEqual(rev["loss_m"], -.00955)

  def test_reject_invalid_clock(self):
    trace = history([1.]*6)
    for stamp in (.0, .001, .05, .07):
      with self.assertRaises(ValueError):
        rear.window((trace, trace), stamp, (.05, .05))
    with self.assertRaises(ValueError):
      rear.window((trace, trace), .01, (.06, .05))
    with self.assertRaises(ValueError):
      rear.at(*trace, .051)
    with self.assertRaises(AssertionError):
      next(rear.rows((np.zeros(6), np.ones(6)), .01, (.05, .05)))


class TestEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.groups, cls.prior = study.references(ROOT)
    cls.rows = read("inward_tail")
    cls.samples = read("inward_tail_examples")
    cls.late = read("inward_tail_late")
    cls.table = {(int(r["case"]), r["driver"]): r for r in cls.rows}

  def test_cohort(self):
    self.assertEqual(len(self.groups), 35)
    self.assertEqual((len(self.table), len(self.rows)), (70, 70))
    for i, (case, pair) in enumerate(self.groups.items(), 1):
      for method in study.driver.DRIVERS:
        r = self.table[i, method]
        self.assertEqual(r["front"], pair)
        self.assertEqual((r["plant"], int(r["delay"]), r["scene"]), (case.plant, case.delay, case.scene))
        self.assertEqual(r["change_s"], self.prior[case, "guard"]["new_s"])
        for label in study.ARMS:
          result = self.prior[case, label]
          self.assertEqual(float(r[label+"_until_s"]), float(result["contact_s"] or 25.))
        self.assertEqual(int(r["early"])+int(r["eligible"]), 128)
        self.assertEqual(sum(int(r[k]) for k in ("clear", "spread_only", "guard_only", "both")), int(r["eligible"]))
        self.assertLess(float(r["last_early_s"]), float(r["change_s"]))
        self.assertEqual(bool(r["same_as"]), case.scene == "jump")
        if r["same_as"]:
          old = self.table[int(r["same_as"]), method]
          self.assertEqual(old["scene"], "twitch")
          for key in r.keys()-{"case", "scene", "same_as"}:
            self.assertEqual(r[key], old[key])

  def test_examples(self):
    samples = set()
    for r in self.samples:
      i, method = int(r["case"]), r["driver"]
      row = self.table[i, method]
      self.assertFalse(row["same_as"])
      if "sample" in r["reason"].split("+"):
        samples.add((i, method))
        self.assertEqual([float(r[k]) for k in ("lag_s", "cap", "initial_m")], [1.5, 2.5, 12.])
      if r["event"] == "early":
        self.assertLess(float(r["pre_time_s"]), float(row["change_s"]))
        self.assertFalse(any(r[k] for k in ("guard_min_m", "paired_end_s", "spread_min_m", "change_m", "longer")))
        continue
      end = min(float(row[k+"_until_s"]) for k in study.ARMS)
      self.assertAlmostEqual(float(r["paired_end_s"]), min(end, *[float(r[k+"_hit_s"] or end) for k in study.ARMS]))
      self.assertAlmostEqual(float(r["loss_m"]), float(r["spread_min_m"])-float(r["guard_min_m"]), delta=.000011)
      for arm in study.ARMS:
        self.assertLessEqual(float(r[arm+"_min_m"]), min(float(r[arm+"_end_m"]), float(r["change_m"])))
      if r["full_kph"]:
        self.assertGreater(float(r["full_time_s"]), end)
    self.assertEqual(samples, {key for key, r in self.table.items() if not r["same_as"]})

  def test_continuations(self):
    late = Counter()
    for r in self.late:
      key = int(r["case"]), r["driver"]
      row = self.table[key]
      arm = r["arm"]
      self.assertEqual(r["path"], row[arm+"_path"])
      self.assertEqual(float(r["from_s"]), min(float(row[k+"_until_s"]) for k in study.ARMS))
      self.assertGreater(float(r["from_m"]), 0.)
      self.assertLess(float(r["from_s"]), float(r["hit_s"]))
      self.assertLessEqual(float(r["hit_s"]), float(row[arm+"_until_s"]))
      self.assertGreaterEqual(min(float(r[k]) for k in ("ego_kph", "closing_kph")), 0.)
      late[key] += 1
    self.assertEqual(late, Counter({k: int(r["late_hits"]) for k, r in self.table.items()}))

  def test_common_and_later_counterexamples(self):
    c = self.table[2, "speed"]
    self.assertEqual((c["scene"], c["front"], c["early"], c["eligible"]), ("z240_145", "PL", "33", "95"))
    self.assertEqual(c["clear"], c["eligible"])
    a, = [r for r in self.samples if r["case"] == "2" and r["driver"] == "speed" and "sample" in r["reason"]]
    self.assertEqual(a["spread_min_m"], a["guard_min_m"])
    self.assertGreater(float(a["spread_end_m"])-float(a["guard_end_m"]), 3.83)
    for method, hits in (("speed", 9), ("spacing", 17)):
      x, y = self.table[6, method], self.table[7, method]
      self.assertEqual(x["guard_path"], y["guard_path"])
      self.assertNotEqual(x["spread_path"], y["spread_path"])
      self.assertEqual(x["eligible"], x["clear"])
      self.assertEqual(int(x["late_hits"]), hits)
    near, = [r for r in self.late if r["case"] == "6" and r["driver"] == "speed" and r["initial_m"] == "3.0"]
    self.assertAlmostEqual(float(near["hit_s"]), 17.57968, delta=.00001)
    self.assertAlmostEqual(float(near["closing_kph"]), 4.84960, delta=.00001)
    self.assertEqual(float(near["ego_kph"]), 0.)

  def test_distance_extrema(self):
    for key, row in self.table.items():
      self.assertLessEqual(int(row["trip_closer_cm"]), int(row["guard_closer_cm"]))
      self.assertLessEqual(float(row["trip_loss_m"]), float(row["worst_loss_m"]))
      self.assertLessEqual(int(row["late_hits"]), int(row["longer_n"]))
      if row["same_as"]:
        continue
      samples = [r for r in self.samples if (int(r["case"]), r["driver"]) == key and r["event"] != "early"]
      peak_loss = max(min(float(r["pre_min_m"]), float(r["spread_min_m"]))-min(float(r["pre_min_m"]), float(r["guard_min_m"])) for r in samples)
      self.assertAlmostEqual(max(0., peak_loss), float(row["trip_loss_m"]), delta=.000011)
      end = max(float(r["spread_end_m"])-float(r["guard_end_m"]) for r in samples)
      self.assertAlmostEqual(end, float(row["end_loss_m"]), delta=.000011)

  def test_distinct_histories_and_deadlines(self):
    self.assertEqual(sum(int(r["early"]) for r in self.rows), 2450)
    self.assertEqual(sum(int(r["clear"]) for r in self.rows), 6510)
    self.assertEqual(sum(int(r["guard_closer_cm"]) for r in self.rows), 1489)
    self.assertEqual(sum(int(r["trip_closer_cm"]) for r in self.rows), 740)
    stops = [r for r in self.rows if r["front"] in ("FS", "LS")]
    self.assertEqual(sum(int(r["longer_n"]) for r in stops), 4262)
    self.assertEqual(len({r["guard_path"] for r in stops}), 19)
    self.assertEqual(sum(int(r["longer_n"]) for r in stops if r["case"] == r["guard_path"]), 3536)
    cases = list(self.groups)
    unique = {}
    for r in self.late:
      case = cases[int(r["case"])-1]
      self.assertEqual(r["arm"], "guard")
      self.assertEqual(float(r["ego_kph"]), 0.)
      stop = float(self.prior[case, "guard"]["stop2_s"])
      self.assertLess(float(r["from_s"]), stop)
      self.assertLess(stop, float(r["hit_s"]))
      key = tuple(r[k] for k in ("path", "driver", "lag_s", "cap", "initial_m"))
      outcome = r["hit_s"], r["closing_kph"]
      self.assertEqual(unique.setdefault(key, outcome), outcome)
    self.assertEqual((len(self.late), len(unique)), (157, 111))
