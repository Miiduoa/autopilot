"""Check the synthetic packet schedule, both supervision modes and the saved event timelines."""
import os
import unittest
from unittest.mock import patch

from openpilot.tools.corolla_sil import camera_supervision as cs
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


def packet(case, tick):
  return next(m for m in cs.packets(case, tick) if m.which() == case.service)


class TestCameraSupervision(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    rows = read("camera_supervision")
    cls.saved = {(cs.Case(r["fault"], r["service"], int(r["fault_ticks"]), r["wide_present"] == "True"), r["simulation"] == "True"): r
                 for r in rows}
    if len(cls.saved) != len(rows):
      raise ValueError("Duplicate supervision case")

  def test_only_contents_fail_with_fresh_metadata(self):
    for fault in ("frozen", "black"):
      case = cs.Case(fault)
      prior = packet(case, -5).narrowRoadCameraState
      for tick in (0, 5, case.ticks - 5, case.ticks):
        clean = packet(cs.Case("normal"), tick)
        seen = packet(case, tick)
        before, after = clean.narrowRoadCameraState, seen.narrowRoadCameraState
        self.assertTrue(seen.valid)
        self.assertEqual(seen.logMonoTime, clean.logMonoTime)
        self.assertEqual((after.frameId, after.timestampEof), (before.frameId, before.timestampEof))
        bad = prior.image if fault == "frozen" else bytes([16] * 4 + [128] * 2)
        self.assertEqual(after.image, bad if tick < case.ticks else before.image)
    delayed = packet(cs.Case("delayed"), 0)
    self.assertEqual(packet(cs.Case("normal"), 0).logMonoTime - delayed.logMonoTime, 1_200_000_000)
    self.assertEqual(delayed.logMonoTime, delayed.narrowRoadCameraState.timestampEof)

  def test_grid_counts_and_soft_disable_clock(self):
    self.assertEqual(len(self.saved), 34)
    self.assertEqual(set(self.saved), {(case, sim) for case in cs.CASES for sim in (False, True)})
    for (case, sim), r in self.saved.items():
      self.assertEqual(r["simulation"], str(sim))
      self.assertEqual(r["wide_present"], str(case.wide_present))
      self.assertEqual(int(r["fault_packets"]), 0 if case.fault == "silent" else case.ticks // (10 if case.fault == "10hz" else 5))
      self.assertEqual(int(r["recovery_ticks"]), 200)
      self.assertEqual(int(r["max_packet_age_ms"]), 1200 if case.fault == "delayed" else 0)
      self.assertEqual(r["first_invalid"], "0" if case.fault == "invalid" else "")
      self.assertEqual(r["first_soft"], r["first_no_entry"])
      self.assertEqual(r["end_engageable"], "True")
      self.assertEqual(r["end_active"], str(not r["first_inactive"]))
      if r["events"]:
        changes = [item.split("=") for item in r["events"].split("|")]
        self.assertEqual(changes[0][0], r["first_soft"])
        self.assertEqual(changes[-1], [r["first_clear"], "clear"])
        self.assertEqual(int(r["event_ticks"]), int(r["first_clear"]) - int(r["first_soft"]))
        expected_off = int(r["first_soft"]) + 300
        self.assertEqual(r["first_inactive"], str(expected_off) if expected_off < int(r["first_clear"]) else "")
      else:
        self.assertEqual((r["first_no_entry"], r["first_clear"], r["first_inactive"], r["event_ticks"]), ("", "", "", "0"))
      active = int(r["first_inactive"] or (case.ticks + 200))
      self.assertEqual(int(r["active_fault"]), min(case.ticks, active))
      self.assertEqual(int(r["active_recovery"]), max(0, active - case.ticks))

  def test_all_event_paths(self):
    comm = "0=commIssue|400=clear"
    camera = "45=cameraMalfunction|400=cameraFrameRate|500=clear"
    expected = {
      cs.Case("invalid"): comm, cs.Case("invalid", cs.CABIN): comm,
      cs.Case("silent", ticks=50): "45=cameraMalfunction|50=clear",
      cs.Case("silent", ticks=340): "45=cameraMalfunction|340=cameraFrameRate|440=clear",
      cs.Case("silent"): camera, cs.Case("silent", cs.WIDE): camera, cs.Case("silent", cs.CABIN): camera,
      cs.Case("10hz", ticks=900): "505=cameraFrameRate|970=clear",
      cs.Case("silent", cs.MODEL): "45=commIssue|400=commIssueAvgFreq|500=clear",
      cs.Case("drop_1.01pct", cs.MODEL): "0=modeldLagging|400=clear",
    }
    for (case, sim), r in self.saved.items():
      events = {cs.Case("invalid"): comm} if sim else expected
      self.assertEqual(r["events"], events.get(case, ""))
      lost = not sim and case.fault == "silent" and case.ticks >= 50
      freq = str(case.ticks) if lost and case.ticks >= 340 else ""
      self.assertEqual(r["first_not_alive"], "45" if lost else "")
      self.assertEqual(r["first_bad_freq"], "505" if not sim and case.fault == "10hz" else freq)
    # Delivery resumes first. The frequency warning continues the existing soft-disable timer.
    r = self.saved[cs.Case("silent", ticks=340), False]
    self.assertEqual((r["active_recovery"], r["first_inactive"], r["first_clear"]), ("5", "345", "440"))

  @unittest.skipUnless(cs.PC, "Desktop simulation only")
  def test_replay_reproduces_csv_and_restores_process(self):
    def process_state():
      return cs.selfdrived.SIMULATION, cs.selfdrived.REPLAY, cs.selfdrived.VisionIpcClient, cs.messaging.sub_sock, cs.messaging.PubMaster

    original = process_state()
    with patch.dict(os.environ, SIMULATION="1", REPLAY="1"):
      for case, sim in ((cs.Case("silent", ticks=340), False), (cs.Case("silent", ticks=340), True), (cs.Case("invalid"), True),
                        (cs.Case("silent", cs.WIDE, wide_present=False), False), (cs.Case("frozen"), False), (cs.Case("10hz", ticks=900), False)):
        row = cs.probe(case, sim)
        self.assertEqual({k: str(v) if v is not None else "" for k, v in row.items()}, self.saved[case, sim])
        self.assertEqual((os.environ["SIMULATION"], os.environ["REPLAY"]), ("1", "1"))
        self.assertEqual(process_state(), original)
