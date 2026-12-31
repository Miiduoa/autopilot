"""20 Hz target audit against small, deterministic synthetic trajectories."""
from dataclasses import replace
from types import SimpleNamespace
from typing import cast
import unittest

import numpy as np

from openpilot.tools.corolla_sil.moving_gate import Selection, Virtual, swept_depths, swept_observations
from openpilot.tools.corolla_sil.moving_replay import Decision
from openpilot.tools.corolla_sil.moving_trace import Box, Tick, contact_trace, restarts, tag, timeline, verify
from openpilot.tools.corolla_sil.sim import Result
from openpilot.tools.corolla_sil.test_moving_projection import series, trajectory


def result(n: int) -> Result:
  cols = {name: np.zeros(n) for name in ("x", "enabled", "pcm_cmd", "a_true", "a_target", "v_true", "acc_sent")}
  return cast(Result, SimpleNamespace(cols=cols, t=np.arange(n) / 100.))


def decisions(plan, travel: np.ndarray) -> list[Decision]:
  selection = Selection(plan) if isinstance(plan, Virtual) else None
  history = []
  for i, x in enumerate(travel[::5]):
    lines = selection.at(i, x) if selection else plan[i // 2]
    history.append(Decision(lines, next((b for b in lines if b > x), None), -1., False))
  return history


class TestTrace(unittest.TestCase):
  def test_fixed_keeps_only_unpassed_and_drops_across_odd_tick(self):
    a, b = Box(2, 0, 5., .2), Box(2, 8, 7., -.2)
    plan = ((), (), (a.bound, b.bound), (a.bound, b.bound), ())
    boxes = [[], [], [a, b], [], []]
    r = result(41)
    r.cols["x"][25:30] = a.bound
    r.cols["x"][30:] = b.bound
    r.cols["enabled"][25:] = 1.
    log = decisions(plan, r.cols["x"])
    ticks = tag(boxes, plan, 1, r.cols["x"], log, .4)
    self.assertEqual([t.chosen for t in ticks[4:]], [(a,), (b,), (), (), ()])
    self.assertEqual(ticks[6].loss, "passed")
    self.assertEqual(timeline(ticks, r, .4)["switches"], 1)
    trace = contact_trace(ticks, 8, {8: 2}, log, r, .4)
    self.assertEqual((trace["match_s"], trace["candidate_s"], trace["chosen_s"]), (.2, .2, .25))
    self.assertEqual((trace["nearer_ticks"], trace["chosen_ticks"], trace["behind_ticks"]), (1, 1, 2))
    self.assertAlmostEqual(trace["gap_m"], 2.)
    self.assertEqual(trace["error_m"], -.2)
    zero = contact_trace(ticks, 0, {0: 2}, log, r, .4)
    self.assertEqual(zero["chosen_s"], .2)
    self.assertIsNone(zero["enabled_chosen_s"])

  def test_replacement_by_unusable_box(self):
    a, b = Box(2, 2, 12., 0.), Box(3, -1, 1., None)
    plan = ((), (), (a.bound,), (b.bound,))
    x = np.zeros(31)
    ticks = tag([[], [], [a], [b]], plan, 3, x, decisions(plan, x), .3)
    self.assertEqual(ticks[-1], Tick((b,), (), "replaced"))

  def test_ties_keep_both_origins_after_deduplication(self):
    a, b = Box(2, 7, 12., 2.), Box(3, -1, 12., None)
    plan = Virtual(((), (), (12.,), (12.,), ()), True)
    r = result(41)
    ticks = tag([[], [], [a], [b], []], plan, 3, r.cols["x"], decisions(plan, r.cols["x"]), .4)
    self.assertEqual(ticks[6].chosen, (a, b))
    counts = timeline(ticks, r, .4)
    self.assertEqual((counts["ties"], counts["unmatched_only"], counts["held_only"]), (3, 0, 1))

  def test_expiry_at_standstill_and_clipping(self):
    a = Box(2, 3, 35., 2.)
    boxes = [[], [], [a, Box(2, 7, 35.01, 0.)], [], [], [], []]
    plan = Virtual(((), (), (35., 35.01), (), (), (), ()), False, hold=1, stopped_hold=3)
    r = result(61)
    log = decisions(plan, r.cols["x"])
    ticks = tag(boxes, plan, 3, r.cols["x"], log, .6)
    self.assertEqual(ticks[11].chosen, (a,))
    self.assertEqual(ticks[12].loss, "expired")
    early = tag(boxes, plan, 3, r.cols["x"], log, .199999)
    self.assertEqual(len(early), 4)
    missing = contact_trace(early, 3, {3: 2}, log, r, .199999)
    self.assertIsNone(missing["match_s"])
    self.assertIsNone(missing["chosen_s"])
    self.assertTrue(all(v is None for v in contact_trace(early, None, {}, log, r, .199999).values()))

  def test_disagreement_rejected_before_reporting(self):
    a = Box(2, 7, 12., 2.)
    plan = ((), (), (a.bound,))
    x = np.zeros(21)
    log = decisions(plan, x)
    for wrong in (replace(log[-1], line=None), replace(log[-1], candidates=())):
      with self.assertRaises(ValueError):
        tag([[], [], [a]], plan, 0, x, log[:-1] + [wrong], .2)
    for boxes in ([[], [], [replace(a, received=3)]], [[], []], [[replace(a, received=0)], [], []]):
      with self.assertRaises(ValueError):
        tag(boxes, plan, 0, x, log, .2)

  def test_controls_represent_held_values(self):
    r = result(31)
    r.cols["enabled"][17:] = 1.
    r.cols["a_target"][:] = -.5
    r.cols["pcm_cmd"][19:] = -1.
    r.cols["acc_sent"][21] = 1.
    r.cols["a_true"][27:] = -1.
    counts = timeline([Tick((), (), None)] * 6, r, .269)
    self.assertEqual((counts["plan_decel_s"], counts["pcm_decel_s"], counts["plant_decel_s"]), (.17, .21, None))

  def test_two_distinct_departures_and_last_sample(self):
    r = result(61)
    r.cols["v_true"][20:34] = .001
    r.cols["v_true"][48:] = 1.
    r.cols["a_target"][48:] = -1.
    r.cols["pcm_cmd"][52:] = -1.
    ticks = [Tick((), (), None)] * 11
    ticks[8] = Tick((), (Box(3, -1, 25., None),), None)
    ticks[9] = Tick((), (), "expired")
    ticks[10] = Tick((), (Box(5, 0, 15., 1.),), None)
    a, b = restarts(ticks, r, .519)
    self.assertEqual((a["restart_s"], a["finish_s"], a["stopped_again"]), (.20, .34, True))
    self.assertEqual((b["restart_s"], b["finish_s"], b["stopped_again"]), (.48, .51, False))
    self.assertEqual((b["prior_owners"], b["loss_s"], b["recover_s"], b["recover_owners"]), ("-1", .45, .5, "0"))
    self.assertEqual((b["negative_plan_samples"], b["negative_pcm_samples"]), (4, 0))

  def test_verify_unrounded_and_missing(self):
    verify({"v": 1.234567, "t": None}, {"v": "1.23457", "t": ""})
    with self.assertRaises(ValueError):
      verify({"v": 1.23456}, {"v": "1.23457"})

  def test_sensitivity_is_symmetric_and_never_narrows(self):
    poses = trajectory(6)
    for sign in (-1, 1):
      obs = series([1.50 * sign])
      self.assertEqual(swept_depths(obs, poses, 0, 4)[2], ())
      self.assertEqual(swept_depths(obs, poses, 0, 4, half_width=1.5)[2], (10.,))
      frames, indices, depths = swept_observations(obs, poses, 0, 4, half_width=1.8)
      self.assertEqual((frames.tolist(), indices.tolist(), depths.tolist()), ([2], [0], [10.]))
    for invalid in (1.19, -2., np.inf, np.nan):
      with self.assertRaises(ValueError):
        swept_depths(series([0.]), poses, 0, 4, half_width=invalid)
