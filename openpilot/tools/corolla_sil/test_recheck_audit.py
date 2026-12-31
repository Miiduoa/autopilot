"""Validate independent reconstruction of the deferred 35 m check and the scoring cutoff."""
from dataclasses import replace
import unittest

import numpy as np

from openpilot.tools.corolla_sil.moving_gate import Selection, Virtual
from openpilot.tools.corolla_sil.moving_recheck import audit
from openpilot.tools.corolla_sil.moving_replay import Decision
from openpilot.tools.corolla_sil.moving_trace import tag


def observe(plan: Virtual, travel: np.ndarray) -> list[Decision]:
  gate = Selection(plan)
  decisions = []
  for tick, x in enumerate(travel[::5]):
    candidates = gate.at(tick, x)
    line = next((v for v in candidates if v > x), None)
    decisions.append(Decision(candidates, line, 0., False))
  return decisions


class TestRecheckAudit(unittest.TestCase):
  def test_partial_age_bins_and_receipt_are_not_capture_time(self):
    travel = np.arange(61) / 10.
    plan = Virtual(((), (), (37.5,), (), (), (), ()), False, recheck=True)
    observed = observe(plan, travel)
    self.assertEqual(audit(plan, travel, observed, .299)["recheck_ticks"], 0)
    first = audit(plan, travel, observed, .3)
    self.assertEqual((first["receipt_s"], first["recheck_s"], first["checked_ticks"]), (.2, .3, 7))
    self.assertEqual((first["receipt_m"], first["recheck_m"]), (35.5, 34.5))
    self.assertAlmostEqual(first["first_bound_m"], 35.7)
    for end, expected in ((.3, (1, 0, 0)), (.35, (2, 0, 0)), (.4, (2, 1, 0)), (.6, (2, 2, 2))):
      output = audit(plan, travel, observed, end)
      self.assertEqual(output["recheck_ticks"], sum(expected))
      self.assertEqual(tuple(output[f"age{k}_ticks"] for k in (1, 2, 3)), expected)

  def test_expiry_and_candidate_mismatch_even_after_scoring_end(self):
    travel = np.arange(41) / 10.
    plan = Virtual(((36., 36., 36.5), (), (), (), ()), False, recheck=True)
    observed = observe(plan, travel)
    audit(plan, travel, observed, .3)
    for i, wrong in ((2, replace(observed[2], line=36.)), (3, replace(observed[3], candidates=())), (8, observed[6])):
      changed = observed.copy()
      changed[i] = wrong
      with self.assertRaisesRegex(ValueError, "tick " + str(i)):
        audit(plan, travel, changed, .1)
    with self.assertRaises(ValueError):
      tag([[] for _ in plan.depths], plan, 3, travel, observed, .3)

  def test_differential_histories_including_stops_and_duplicates(self):
    rng = np.random.default_rng(8301)
    for _ in range(70):
      motion = rng.choice([0., 0., .25, .75, 1.5], size=40)
      path = np.r_[0., np.cumsum(motion)]
      travel = np.interp(np.arange(401), 10 * np.arange(41), path)
      depths = tuple(tuple(float(x + d) for d in rng.choice([-1., .5, 19., 35., 35.01, 36., 36., 38.], size=int(rng.integers(4))))
                     for x in path)
      plan = Virtual(depths, False, hold=int(rng.integers(4)), stopped_hold=12, recheck=True)
      result = audit(plan, travel, observe(plan, travel), 4.)
      self.assertEqual(result["checked_ticks"], 81)
      self.assertEqual(result["recheck_ticks"], sum(result[f"age{k}_ticks"] for k in (1, 2, 3)))

  def test_invalid_dimensions_nonfinite_and_missing_flag(self):
    travel = np.zeros(21)
    plan = Virtual(((), (), ()), False, recheck=True)
    observed = observe(plan, travel)
    for p, x, actions, end in ((replace(plan, recheck=False), travel, observed, .2), (plan, travel[:-1], observed, .2),
                               (plan, travel, observed, np.nan), (plan, travel, observed[:-1], .2),
                               (plan, np.full_like(travel, np.inf), observed, .2)):
      with self.assertRaises(ValueError):
        audit(p, x, actions, end)
