"""The virtual source timeline is independent of what the log can observe."""
import unittest
from dataclasses import replace

import numpy as np

from openpilot.common.hardware import PC
from openpilot.tools.corolla_sil.drive_check import read_drive
from openpilot.tools.corolla_sil.pcs_faults import CASES, END, START, as_log, run_case, score
from openpilot.tools.corolla_sil.sim import isolated_params

SCENARIOS = {c.name: c for c in CASES}


@unittest.skipUnless(PC, "Desktop simulation only")
class TestPCSReplay(unittest.TestCase):
  def replay(self, case):
    r, trace = run_case(case, 2)
    with isolated_params():
      d = read_drive(as_log(trace))
    self.assertEqual(d.aeb.positive, d.pcs_coverage.fresh_active)
    return r.cols, trace, score(case, 2, r, d.pcs_coverage)

  def test_hidden_pulse_indistinguishable_from_absence(self):
    case = SCENARIOS["hidden_pulse"]
    _, trace, pulse = self.replay(case)
    _, no_pulse, clear = self.replay(replace(case, active=False))
    self.assertEqual(trace, no_pulse)
    self.assertEqual((pulse.source_ticks, pulse.missed_ticks), (1, 1))
    self.assertEqual((clear.source_ticks, clear.missed_ticks), (0, 0))
    self.assertEqual((pulse.log_active, pulse.log_unknown_other, pulse.log_ambiguous_batches), (0, 0, 0))

  def test_delay_shifts_observations_not_source(self):
    case = SCENARIOS["delay_120ms"]
    c, _, s = self.replay(case)
    self.assertEqual((s.missed_ticks, s.lingering_ticks), (case.delay, case.delay))
    np.testing.assert_array_equal(np.flatnonzero(c["stock_aeb"]), np.arange(START, END) + case.delay)
    fresh_pos = (c["acc_sent"] > 0.) & (c["cancel_req"] == 0.) & (c["pcm_cmd"] > 0.)
    self.assertEqual(s.positive_without_flag, fresh_pos[START:START + case.delay].sum())
    self.assertEqual(s.log_active, fresh_pos[START + case.delay:END + case.delay].sum())

  def test_timeout_disengages_and_stays_disengaged_after_recovery(self):
    c, _, s = self.replay(SCENARIOS["timeout_during"])
    invalid = np.flatnonzero(c["can_valid"][START:] == 0.) + START
    self.assertGreater(len(invalid), 0)
    self.assertTrue(c["can_valid"][-1])
    self.assertFalse(c["enabled"][invalid[0]:].any())
    self.assertFalse(s.enabled_end)
    self.assertGreater(s.cancel_tx, 0)
    self.assertEqual(s.positive_after, 0)
