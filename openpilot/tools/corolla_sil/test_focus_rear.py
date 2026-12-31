"""Exhaustive combinations of anonymous reports and rear-vehicle delays."""
from collections import Counter
from types import SimpleNamespace
import unittest

import numpy as np

from openpilot.tools.corolla_sil import focus_rear
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


class TestRear(unittest.TestCase):
  def test_partition_excludes_reports_outside_capture_or_delivery(self):
    b = SimpleNamespace(frames=np.array([278, 279, 280, 280, 300, 330, 334, 335, 339]),
                        tracks=np.array([1, 2, 2, 5, 3, 5, 6, 7, 8]))
    mask = np.ones(9, dtype=bool)
    bits = focus_rear.partition(b, mask)
    np.testing.assert_array_equal(bits, [0, 1, 1, 4, 2, 4, 8, 0, 0])
    mask[6] = False
    with self.assertRaises(ValueError):
      focus_rear.partition(b, mask)

  def test_packet_and_track_mapping_after_decisions(self):
    rows = read("focus_packets")
    self.assertEqual(Counter((r["bit"], r["track"], r["owner"]) for r in rows),
                     {("1", "42", "49"): 1, ("2", "44", "50"): 9, ("4", "53", "57"): 9, ("8", "54", "56"): 9})
    for r in rows:
      self.assertAlmostEqual(float(r["receipt_s"]), (int(r["frame"])-279+5)/10.)
      self.assertEqual(r["entry"], "-2")
      self.assertGreaterEqual(float(r["score"]), .5)

  def test_every_subset_and_reaction(self):
    data = read("focus_rear")
    packets = read("focus_packets")
    self.assertEqual([int(r["mask"]) for r in data], list(range(16))*2)
    for r in data:
      subset = int(r["mask"])
      self.assertEqual(int(r["added"]), sum(bool(int(p["bit"]) & subset) for p in packets))
      self.assertGreater(float(r["gap_m"]), 0.)
      self.assertGreater(float(r["gps_gap_m"]), 0.)
      for delay, critical in ((10, 0), (15, 2), (20, 3)):
        name = f"d{delay}_"
        hit = bool(r[name+"contact_s"])
        self.assertEqual(hit, bool(subset & critical))
        self.assertEqual(hit, float(r[name+"critical_gap_m"]) >= 10.)
        if hit:
          self.assertGreater(float(r[name+"contact_s"]), float(r["prefix_2m_s"]))
          self.assertGreater(float(r[name+"closing_kph"]), 0.)

  def test_matrix_endpoints_match_rebuilt_trajectories(self):
    pairs = {(r["run"], r["mode"]): r for r in read("focus_replay")}
    for r in read("focus_rear"):
      if r["mask"] not in ("0", "15"):
        continue
      ref = pairs[r["run"], "prior" if r["mask"] == "0" else "extra"]
      for k in ("added", "wait_s", "decel_s", "gap_m", "gps_gap_m", "stop_s", "terminal_stop", "restarts", "peak_decel"):
        self.assertEqual(ref[k], r[k])
      for k in ("min_gap_m", "contact_s", "closing_kph"):
        self.assertEqual(ref["rear_"+k], r["d15_"+k])
