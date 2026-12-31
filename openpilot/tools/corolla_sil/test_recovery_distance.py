"""Independent straight-road checks of the optimistic stopping-distance calculation."""
from collections import Counter
from dataclasses import replace
import math
import unittest

import numpy as np

from openpilot.tools.corolla_sil import recovery_distance as rd
from openpilot.tools.corolla_sil.plant import ACCEL_MIN, CorollaPlant, NOMINAL, PESSIMISTIC
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


class TestDistance(unittest.TestCase):
  def test_one_tick_response_and_zero(self):
    immediate = replace(NOMINAL, brake_tau=.01)
    self.assertEqual(rd.lower_distance(0., .5, immediate), 0.)
    self.assertAlmostEqual(rd.lower_distance(.02, 0., immediate), .0001)
    self.assertAlmostEqual(rd.lower_distance(3.5, 0., immediate), 1.75)

  def test_geometric_series_speed_solution(self):
    for plant in (NOMINAL, PESSIMISTIC):
      ratio = 1.-rd.DT / plant.brake_tau
      floor = ACCEL_MIN * plant.gain
      count = np.arange(2001)
      for initial in (0., -1., .6):
        for speed in (1., 10., 15., 25.):
          v = speed + rd.DT * (floor*count + (initial - floor)*ratio*(1.-ratio**count)/(1.-ratio))
          self.assertLess(v[-1], 0.)
          predicted = float(np.trapezoid(np.maximum(v, 0.), dx=rd.DT))
          self.assertAlmostEqual(rd.lower_distance(speed, initial, plant), predicted, places=9)

  def test_bound_vs_delayed_and_weaker_synthetic_responses(self):
    for params in (NOMINAL, PESSIMISTIC):
      for v in (10., 15.):
        for request in (ACCEL_MIN, -2., -1.5):
          car = CorollaPlant(params, v0=v)
          distance = v*params.brake_delay + rd.lower_distance(v, 0., params)
          for _ in range(2000):
            if car.standstill:
              break
            car.step(request, True)
          self.assertTrue(car.standstill)
          if request == ACCEL_MIN:
            self.assertAlmostEqual(car.x, distance)
          else:
            self.assertGreater(car.x, distance)

  def test_invalid_state_and_incompatible_model(self):
    for v, a, p in ((math.nan, 0., NOMINAL), (5., math.inf, NOMINAL), (5., -4., NOMINAL), (-1., 0., NOMINAL),
                    (5., 0., replace(NOMINAL, gain=0.)), (5., 0., replace(NOMINAL, brake_tau=.8)),
                    (5., 0., replace(NOMINAL, brake_tau=.001))):
      with self.assertRaises(ValueError):
        rd.lower_distance(v, a, p)

  def test_entry_and_receipt_in_all_windows(self):
    rows = read("recovery_distance")
    self.assertEqual(len(rows), 60)
    self.assertEqual(len({(r["kph"], r["plant"], r["frame"], r["range_m"]) for r in rows}), len(rows))
    counts: Counter = Counter()
    for r in rows:
      kph, plant = int(r["kph"]), r["plant"]
      self.assertAlmostEqual(float(r["range_m"]) - 1.80, float(r["receipt_available"]))
      if not r["first_s"]:
        self.assertTrue(all(not value for key, value in r.items() if key.startswith("entry_")))
        counts[kph, "missing"] += 1
      else:
        self.assertTrue(0. <= float(r["first_s"]) - int(r["frame"])/10. <= .300001)
        self.assertLessEqual(float(r["entry_available"]), 33.2)
        self.assertEqual(float(r["entry_margin_m"]) < 0., kph == 54)
        counts[kph, "admitted"] += 1
        if float(r["receipt_margin_m"]) > 0. > float(r["entry_margin_m"]):
          counts[kph, "lost_margin"] += 1
          self.assertEqual(plant, "nominal")
      for prefix in ("receipt_", "entry_"):
        if not r[prefix+"lower_m"]:
          continue
        stop = float(r[prefix+"lower_m"])
        self.assertAlmostEqual(float(r[prefix+"available"]) - stop, float(r[prefix+"margin_m"]), delta=1.1e-5)
        self.assertGreater(stop, float(r[prefix+"instant"]) + float(r[prefix+"queued_m"]))
    self.assertEqual(counts, {(54, "lost_margin"): 16, (54, "admitted"): 42, (54, "missing"): 2,
                              (36, "admitted"): 12, (36, "missing"): 4})

  def test_repeated_stationary_person_at_34_m(self):
    rows = {(r["kph"], r["plant"]):r for r in read("recovery_distance") if r["range_m"] == "34.0"}
    self.assertEqual([rows["54", plant]["receipt_lower_m"] for plant in ("nominal", "slow")], ["34.9608", "41.40385"])
    for r in read("recovery_gap"):
      if r["mode"] == "continuous":
        feasible = float(rows[r["kph"], r["plant"]]["receipt_margin_m"]) > 0.
        self.assertEqual(feasible, r["contact"] == "False")
