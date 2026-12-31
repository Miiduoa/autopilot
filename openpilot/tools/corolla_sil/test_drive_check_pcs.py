"""Synthetic rlog packets only. No hardware, planner, or vehicle actuation."""
import unittest

import numpy as np

from opendbc.can import CANPacker
from opendbc.car.can_definitions import CanData
from openpilot.cereal import messaging
from openpilot.tools.corolla_sil import drive_check as dc
from openpilot.tools.corolla_sil.simulated_car import SimulatedCorolla


class TestDriveCheckPCS(unittest.TestCase):
  def setUp(self):
    self.car = SimulatedCorolla(v0=10., acc_type=2)
    self.packer = CANPacker(dc.DBC)
    self.log = []
    self.packet(0, None)  # first CarState update subscribes to the camera signals
    for ms in (10, 20):
      self.packet(ms, False)

  def command(self, accel, *, cancel=False, src=128):
    return CanData(*self.packer.make_can_msg("ACC_CONTROL", src, {"ACCEL_CMD": accel, "CANCEL_REQ": cancel}))

  def packet(self, ms, active, *extra, valid=True):
    frames = [f for f in self.car.can_frames(stock_aeb=bool(active)) if active is not None or f.address != dc.PRE_COLLISION]
    frames.extend(extra)
    event = messaging.new_message("can", len(frames), valid=valid)
    event.logMonoTime = 1_000_000_000 + ms * 1_000_000
    for c, f in zip(event.can, frames, strict=True):
      c.address, c.dat, c.src = f
    self.log.append(event.as_reader())

  def test_fresh_only_and_no_retained_command(self):
    self.packet(30, False, self.command(1.))
    self.packet(40, True)
    self.packet(50, None, self.command(.001), self.command(-.1))
    self.packet(60, True)
    self.packet(70, True, self.command(.35))
    self.packet(80, False, self.command(1.))
    d = dc.read_drive(self.log)
    self.assertEqual((d.aeb.active, d.aeb.matched, d.aeb.positive), (3, 3, 2))
    self.assertAlmostEqual(d.aeb.peak, .35)
    f = dc.check_aeb_overlap(d)
    self.assertEqual(f.level, dc.FAIL)
    self.assertIn("0.050 秒", f.detail)
    self.assertIn("10.0 ms", f.detail)
    self.assertIn(f, dc.analyze(d))

  def test_expiry_cancel_and_other_senders(self):
    self.packet(30, True, self.command(.5, cancel=True), self.command(.5, src=2), self.command(.5, src=0))
    self.packet(80, None, self.command(-.01))
    self.packet(81, None, self.command(.5))
    d = dc.read_drive(self.log)
    self.assertEqual((d.aeb.matched, d.aeb.cancelled, d.aeb.stale), (1, 1, 1))
    self.assertEqual(dc.check_aeb_overlap(d).level, dc.NOTE)

  def test_bad_checksums_and_short_frames_do_not_reuse_cached_values(self):
    tx = self.command(.5)
    pcs = CanData(*self.packer.make_can_msg("PRE_COLLISION", 2, {"PRECOLLISION_ACTIVE": 1, "FORCE": -2000}))
    for ms, f in ((30, tx), (50, pcs)):
      active = True if f == tx else None
      self.packet(ms, active, f._replace(dat=f.dat[:-1]))
      self.packet(ms + 10, active, f._replace(dat=f.dat[:-1] + bytes([f.dat[-1] ^ 1])))
    self.packet(70, None, tx)
    d = dc.read_drive(self.log)
    self.assertEqual(d.aeb.invalid, 4)
    self.assertEqual(dc.check_aeb_overlap(d).level, dc.NODATA)

  def test_invalid_packet_and_backwards_time_require_new_observation(self):
    self.packet(30, True)
    self.packet(40, None, self.command(.2), valid=False)
    self.packet(50, None, self.command(.2))
    self.packet(70, True)
    self.packet(60, None, self.command(.2))
    self.packet(80, None, self.command(.2))
    d = dc.read_drive(self.log)
    self.assertEqual(d.aeb.invalid, 2)
    self.assertEqual(dc.check_aeb_overlap(d).level, dc.NODATA)

  def test_no_intervention_is_not_evidence_of_braking(self):
    self.packet(30, False, self.command(.3))
    self.assertEqual(dc.check_aeb_overlap(dc.read_drive(self.log)).level, dc.NODATA)

  def test_drop_old_commands_and_do_not_latch_cancellation(self):
    self.packet(30, False, self.command(-1.))
    self.packet(130, False)
    self.packet(131, False)
    self.packet(140, False, self.command(.5, cancel=True))
    self.packet(150, False)
    d = dc.read_drive(self.log)
    np.testing.assert_allclose(d.cmd[-5:], [-1., -1., np.nan, np.nan, np.nan])
    np.testing.assert_array_equal(d.cancel_req[-5:], [False, False, False, True, False])

  def test_corruption_and_invalid_packets_discard_history(self):
    tx = self.command(-1.)
    self.packet(30, False, tx)
    self.packet(40, False, tx._replace(dat=tx.dat[:-1]))
    self.packet(50, False)
    self.packet(60, False, tx, valid=False)
    self.packet(70, False)
    d = dc.read_drive(self.log)
    np.testing.assert_allclose(d.cmd[-5:], [-1., np.nan, np.nan, np.nan, np.nan])
    self.assertFalse(d.can_valid[-2])

  def test_positive_buckets_and_boundary(self):
    self.packet(30, True)
    self.packet(80, None, self.command(.2))  # 50 ms is still within the diagnostic window
    self.packet(81, None, self.command(.2))
    self.packet(90, False, self.command(.2))
    self.packet(100, False, self.command(.2))
    self.packet(110, False, self.command(.2, cancel=True), self.command(-.2))
    self.packet(161, None, self.command(.2))
    d = dc.read_drive(self.log)
    p = d.pcs_coverage
    self.assertEqual((p.positives, p.fresh_active, p.fresh_inactive, p.first_clear), (5, 1, 1, 1))
    self.assertEqual((p.uncertain_after_active, p.uncertain_other), (1, 1))
    self.assertEqual(dc.check_pcs_coverage(d).level, dc.WARN)

  def test_two_clear_observations_must_be_adjacent_and_fresh(self):
    self.packet(30, True)
    self.packet(40, False)
    self.packet(50, False, self.command(.2), valid=False)
    self.packet(60, False, self.command(.2))
    self.packet(120, False, self.command(.2))
    self.packet(130, False, self.command(.2))
    d = dc.read_drive(self.log)
    p = d.pcs_coverage
    self.assertEqual((p.invalid_tx, p.positives, p.first_clear, p.fresh_inactive), (1, 3, 2, 1))
    self.assertEqual(dc.check_pcs_coverage(d).level, dc.NOTE)

  def test_same_batch_is_ambiguous(self):
    clear = CanData(*self.packer.make_can_msg("PRE_COLLISION", 2, {}))
    self.packet(30, True, clear, self.command(.2))
    d = dc.read_drive(self.log)
    p = d.pcs_coverage
    self.assertEqual((p.ambiguous_batches, p.uncertain_other, p.fresh_inactive, d.aeb.matched), (1, 1, 0, 0))
    self.assertEqual(dc.check_pcs_coverage(d).level, dc.WARN)

  def test_missing_or_damaged_data_after_active(self):
    self.assertEqual(dc.check_pcs_coverage(dc.read_drive(self.log)).level, dc.NODATA)
    self.packet(30, True)
    clear = CanData(*self.packer.make_can_msg("PRE_COLLISION", 2, {}))
    self.packet(40, None, clear._replace(dat=clear.dat[:-1] + bytes([clear.dat[-1] ^ 1])), self.command(.2))
    self.packet(50, None, self.command(.2))
    d = dc.read_drive(self.log)
    self.assertEqual((d.pcs_coverage.uncertain_after_active, d.pcs_coverage.fresh_active), (2, 0))
    self.assertEqual(dc.check_aeb_overlap(d).level, dc.NODATA)

  def test_sparse_car_side_frame_is_never_a_clean_bill_of_health(self):
    # Toyota mode starts at t=20 ms. An isolated bus-0 frame after the
    # diagnostic settling time still warrants review, even on a short segment.
    ps = messaging.new_message("pandaStates", 1)
    ps.logMonoTime = self.log[-1].logMonoTime
    ps.pandaStates[0].safetyModel = "toyota"
    self.log.append(ps.as_reader())
    self.packet(2040, False, self.command(0., src=0))
    self.packet(2050, False, self.command(.2))
    self.packet(9050, False, self.command(.2))
    d = dc.read_drive(self.log)
    self.assertAlmostEqual(d.judged, .01)
    self.assertEqual(d.ids[0][dc.ACC_CONTROL], 1)
    ref = {"ids": {"0": [], "2": [dc.PRE_COLLISION]}}
    self.assertEqual(dc.check_second_sender(d, ref).level, dc.WARN)
    d.ids[0].clear()
    self.assertEqual(dc.check_second_sender(d, ref).level, dc.NODATA)
    d.judged = 10.
    d.ids[0][dc.PRE_COLLISION] = 1
    self.assertEqual(dc.check_second_sender(d, ref).level, dc.WARN)
    d.ids[0][dc.PRE_COLLISION] = dc.MIN_FRAMES
    self.assertEqual(dc.check_second_sender(d, ref).level, dc.FAIL)

  def test_event_only_relay_fault(self):
    d = dc.Drive()
    d.events["relayMalfunction"] = 1
    self.assertEqual(dc.check_panda(d).level, dc.FAIL)
