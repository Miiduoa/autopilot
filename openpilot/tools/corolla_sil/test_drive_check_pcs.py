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
