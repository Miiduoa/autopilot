"""Source-clock, command timing and paired evidence checks for the desktop phase sweep."""
from collections import Counter
from itertools import product
import unittest
from unittest.mock import Mock

import numpy as np

from openpilot.tools.corolla_sil import rebound_phase as phase
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


def blank() -> phase.Trace:
  result = Mock(blocked_tx=0, safety_invalid=0, can_invalid=0, disengagements=[])
  result.t = np.arange(601) / 100.
  result.cols = {
    "x": 10. * result.t, "v_true": np.full(601, 10.), "a_true": np.zeros(601),
    "a_target": np.zeros(601), "accel_cmd": np.zeros(601), "pcm_cmd": np.zeros(601),
    "acc_sent": (np.arange(601) % 3 == 0).astype(float), "enabled": (result.t > .5).astype(float),
    "can_valid": (result.t > 0.).astype(float),
  }
  return phase.Trace("none", {"end_s": 6., "peak_decel": 0.}, result, [phase.replay.Decision((), None, 0., False)] * 121)


class TestReboundPhase(unittest.TestCase):
  def test_range_relative_to_receipt_and_expiry(self):
    for frame in range(10, 25):
      z = 1.5 * frame + 38.5
      plan = phase.single(frame, z)
      self.assertEqual([(i, row) for i, row in enumerate(plan.depths) if row], [(frame, (z,))])
      selector = phase.replay.Selection(plan)
      active = [i for i in range(121) if selector.at(i, i * .75)]
      self.assertEqual(active, [2 * frame + 6, 2 * frame + 7])
    for i, depth in ((9, 50.), (25, 50.), (12, np.inf)):
      with self.assertRaises(ValueError):
        phase.single(i, depth)

  def test_reversal_requires_a_negative_then_a_positive(self):
    ticks = np.arange(300, 321, 3)
    values = np.array([.4, -1e-8, -.01, .0, 1e-8, .1, -.4])
    self.assertEqual(phase.reversal(ticks, values), (3.06, 3.15))
    self.assertEqual(phase.reversal(ticks, abs(values)), (None, None))
    self.assertEqual(phase.reversal(ticks, -abs(values)), (3., None))
    with self.assertRaises(ValueError):
      phase.reversal(ticks[::-1], values)

  def test_only_sent_frames_through_common_cutoff(self):
    trial, baseline = blank(), blank()
    pcm = trial.result.cols["pcm_cmd"]
    pcm[[130, 132, 135, 141]] = [-2., -.2, -.1, .3]
    stats = phase.response(trial, baseline, 130, 140, 1.409)
    self.assertEqual((stats["phase"], stats["send_delay_ms"], stats["active_sends"]), (1, 20, 3))
    self.assertEqual((stats["min_pcm"], stats["negative_pcm_s"], stats["positive_pcm_s"]), (-.2, 1.32, None))
    extended = phase.response(trial, baseline, 130, 140, 1.41)
    self.assertEqual((extended["active_sends"], extended["positive_pcm_s"]), (3, 1.41))

  def test_selection_absent_and_prefix_verification(self):
    # Synthetic slower trajectory never reaches 35 m within the three receipt periods.
    baseline = blank()
    self.assertTrue(phase.identical(phase.single(10, 48.5), baseline))
    row = phase.measure("nominal", 10, 48.5, baseline, baseline)
    self.assertEqual((row["active_ticks"], row["first_s"], row["expiry_s"]), (0, None, None))
    self.assertEqual((row["delta_ms"], row["delta_kph"]), (0., 0.))
    changed = blank()
    changed.result.cols["pcm_cmd"][95] = .25
    with self.assertRaisesRegex(RuntimeError, "Prefix"):
      phase.measure("nominal", 10, 48.5, changed, baseline)


class TestReboundPhaseEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.rows = read("rebound_phase")

  def test_exact_repeat_of_one_second_cases(self):
    prior = {(r["plant"], r["method"]): r for r in read("recheck_control") if r["initial_kph"] == "54" and float(r["range_m"]) == 38.5}
    for r in self.rows:
      if r["receipt_frame"] != "10":
        continue
      old = prior[r["plant"], "recheck"]
      for key in old.keys() & r.keys():
        self.assertEqual(r[key], old[key], (r["plant"], key))
      for key in ("contact_s", "impact_kph"):
        self.assertEqual(r["ref_" + key], prior[r["plant"], "none"][key])

  def test_grid_startup_and_accepted_messages(self):
    self.assertEqual(len(self.rows), 30)
    self.assertEqual({(r["plant"], int(r["receipt_frame"])) for r in self.rows}, set(product(("nominal", "slow"), range(10, 25))))
    counts = Counter((r["plant"], int(r["phase"])) for r in self.rows)
    self.assertEqual(counts, Counter(dict.fromkeys(product(("nominal", "slow"), range(3)), 5)))
    for r in self.rows:
      receipt = int(r["receipt_frame"])
      first = 10 * receipt + 30
      self.assertEqual((float(r["capture_s"]), float(r["receipt_s"])), ((receipt - 2) / 10., receipt / 10.))
      self.assertTrue(float(r["capture_range_m"]) > float(r["range_m"]) == 38.5)
      self.assertAlmostEqual(float(r["initial_z_m"]) - float(r["receipt_x_m"]), 38.5, delta=1.1e-5)
      self.assertAlmostEqual(float(r["initial_z_m"]) - float(r["bound_m"]), 1.80, delta=1.1e-5)
      self.assertEqual(int(r["active_ticks"]), 2)
      self.assertEqual([round(100 * float(r[k])) for k in ("first_s", "last_s", "expiry_s")], [first, first + 5, first + 10])
      self.assertEqual(int(r["phase"]), first % 3)
      sends = [i for i in range(first, first + 10) if i % 3 == 0]
      self.assertEqual((float(r["first_send_s"]), int(r["send_delay_ms"]), int(r["active_sends"])),
                       (sends[0] / 100., 10 * (sends[0] - first), len(sends)))
      self.assertEqual([int(r[k]) for k in ("can_invalid_ticks", "last_invalid_tick", "first_enabled_tick")], [1, 0, 51])
      self.assertEqual([int(r[k]) for k in ("blocked_tx", "safety_invalid", "can_invalid_after_50", "disengagements")], [0] * 4)

  def test_published_sign_reversals_and_matched_contact_deltas(self):
    # Characterize this fixed table only. The reported adverse deltas are not controller targets.
    for r in self.rows:
      start, end = float(r["first_s"]), float(r["compare_end_s"])
      self.assertEqual(end, min(float(r["contact_s"]), float(r["ref_contact_s"])))
      self.assertAlmostEqual(float(r["delta_ms"]), 1000. * (float(r["contact_s"]) - float(r["ref_contact_s"])), delta=.01001)
      self.assertAlmostEqual(float(r["delta_kph"]), float(r["impact_kph"]) - float(r["ref_impact_kph"]), delta=1.1e-5)
      self.assertTrue(float(r["delta_ms"]) < 0. < float(r["delta_kph"]))
      self.assertTrue(float(r["min_pcm"]) < 0. < float(r["max_pcm"]))
      self.assertTrue(float(r["less_travel_m"]) < 0. < float(r["max_speed_loss_kph"]))
      self.assertEqual(r["negative_pcm_s"], r["first_send_s"])
      self.assertTrue(float(r["expiry_s"]) < float(r["positive_pcm_s"]) < end)
      above = []
      for signal in ("pcm", "accel", "speed", "travel"):
        before, after = float(r[signal + "_below_s"]), float(r[signal + "_above_s"])
        self.assertTrue(start <= before < after <= end)
        above.append(after)
      self.assertEqual(above, sorted(above))
      for field in ("negative_pcm_s", "positive_pcm_s", "pcm_below_s", "pcm_above_s"):
        self.assertEqual(round(100 * float(r[field])) % 3, 0)
