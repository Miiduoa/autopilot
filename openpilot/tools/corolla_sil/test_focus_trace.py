"""Timeline audits independent of SIL hardware or camera inputs."""
from types import SimpleNamespace
import xml.etree.ElementTree as ET
import unittest

import numpy as np

from openpilot.tools.corolla_sil import focus_pair as fp, focus_plot, focus_trace as ft
from openpilot.tools.corolla_sil.test_edge_support import P2
from openpilot.tools.corolla_sil.test_focus_pair import observations
from openpilot.tools.corolla_sil.test_moving_projection import trajectory
from openpilot.tools.corolla_sil.test_moving_replay_evidence import ROOT, read


class TestScoringOnly(unittest.TestCase):
  def test_low_and_high_matches_in_raw_and_tracked_views(self):
    raw = observations()
    raw[:3, 5] = [.27, .48, .49]
    stream, obs = fp.track(raw, 8, P2)
    seq = SimpleNamespace(frames=8, people=np.zeros((8, 11)))
    seq.people[:, 0] = np.arange(8)
    seq.people[:, 1] = 5
    seq.people[:, 2:6] = raw[:, 1:5]
    window = SimpleNamespace(start=2, end=5)
    owners, rows = ft.diagnostic(seq, raw, obs, stream, stream.score >= .5, "square", window)
    np.testing.assert_array_equal(owners, 5)
    self.assertEqual([r["frame"] for r in rows], [2, 3, 4, 5])
    self.assertEqual([r["time_s"] for r in rows], [0., .1, .2, .3])
    self.assertTrue(all(r["max_iou"] == 1. for r in rows))
    self.assertEqual(rows[0]["raw_score"], .49)
    self.assertIsNone(rows[0]["track"])
    self.assertFalse(rows[0]["alert"])
    self.assertTrue(all(r["alert"] for r in rows[1:]))

  def test_mismatch_stops_at_last_real_sample_before_contact(self):
    poses = np.zeros((6, 4, 4))
    poses[:, 2, 3] = [0., 2., 3.2, 3., 1., 10.]
    scene = SimpleNamespace(poses=poses)
    result = SimpleNamespace(cols={"x": np.arange(51)/10.})
    m = ft.mismatch(scene, result, .399, 1, 3)
    self.assertEqual((m["at_capture_m"], m["at_choice_m"]), (-1., 0.))
    self.assertAlmostEqual(m["largest_abs_m"], 1.2)
    self.assertEqual((m["beyond_1m_s"], m["beyond_2m_s"]), (.2, None))
    self.assertEqual(ft.mismatch(scene, result, .4, 1, 3)["beyond_2m_s"], .4)
    for a, b in ((-1, 2), (2, 1), (1, 4)):
      with self.assertRaises(ValueError):
        ft.mismatch(scene, result, .399, a, b)

  def test_preserve_multiplicity_after_late_frame(self):
    a, _ = fp.track(observations(4, 4), 8, P2)
    b, _ = fp.track(observations(), 8, P2)
    flags = fp.select(a, b, trajectory(8), P2, 0)
    case = SimpleNamespace(scene=SimpleNamespace(start=0, end=7), delay=2)
    primary = a, np.full(4, -1)
    extra = b, np.full(8, 5)
    plans = fp.schedules(a, b, flags, 0, 7, 2)
    for mode in fp.MODES:
      boxes, tags = ft.packets(case, mode, primary, extra, flags)
      self.assertEqual(tuple(tuple(sorted(b.depth for b in x)) for x in boxes), plans[mode])
      if mode == "late":
        self.assertEqual([tags[x.owner] for x in boxes[6]], [("square", 4, -1), ("focus", 3, 5)])


class TestCaseEvidence(unittest.TestCase):
  def test_first_label_match_and_actual_track(self):
    rows = read("focus_match")
    for source, first in (("square", (43, 48, 64, 64)), ("focus", (43, 47, 50, 52))):
      data = [r for r in rows if r["source"] == source]
      self.assertEqual([int(r["frame"]) for r in data], list(range(43, 112)))
      self.assertEqual(tuple(next(int(r["frame"]) for r in data if r[k] and r[k] != "False")
                             for k in ("frame", "raw_score", "track", "alert")), first)
      for r in data:
        self.assertAlmostEqual(float(r["time_s"]), (int(r["frame"])-30)/10.)
        if r["raw_score"]:
          self.assertGreaterEqual(float(r["max_iou"]), .5)
        if r["alert"] == "True":
          self.assertTrue(r["track"])
    self.assertEqual([int(r["frame"]) for r in rows if r["source"] == "square" and int(r["frame"]) < 64 and r["raw_score"]],
                     [48, 51, 56, 60, 61, 63])

  def test_stage_times_and_earlier_reference(self):
    data = read("focus_trace")
    self.assertEqual([r["mode"] for r in data], list(fp.MODES))
    reference, = [r for r in read("edge_replay") if r["run"] == "77"]
    for key in ("contact_s", "contact_id", "impact_kph", "gps_impact_kph", "gps_contact_s", "decel_s", "peak_decel"):
      self.assertEqual(data[0][key], reference[key])
    for row in data:
      self.assertEqual(row["first_person"], row["contact_id"])
      self.assertEqual(row["first_choice_5_s"], row["first_receipt_5_s"])
      self.assertEqual(row["first_choice_5_s"], row["first_s"])
      lag = .6 if row["mode"] == "late" else .5
      self.assertAlmostEqual(float(row["first_s"]), (int(row["first_frame"])-30)/10.+lag)
      self.assertAlmostEqual(float(row["target_m"])-float(row["x_m"]), float(row["remaining_m"]), delta=.000011)
      self.assertLess(float(row["remaining_m"]), (float(row["speed_kph"])/3.6)**2/6.)
      times = [float(row[k]) for k in ("first_s", "plan_s", "pcm_s", "decel_s", "contact_s") if row[k]]
      self.assertEqual(times, sorted(times))
    self.assertEqual([r["impact_kph"] for r in data], ["38.00055", "31.10588", "31.10588", "32.47674"])
    self.assertEqual([r["decel_s"] for r in data], ["", "3.16", "3.16", "3.28"])
    for r in data:
      self.assertTrue(float(r["beyond_1m_s"]) < float(r["beyond_2m_s"]) < (int(r["first_frame"])-30)/10.)
      self.assertTrue(2. < float(r["at_capture_m"]) < float(r["at_choice_m"]) < float(r["largest_abs_m"]))

  def test_timeline_is_derived_from_current_results(self):
    chart = focus_plot.render(ROOT)
    self.assertEqual(chart, (ROOT/"focus_timeline.svg").read_text(encoding="utf-8"))
    root = ET.fromstring(chart)
    self.assertEqual(root.attrib["role"], "img")
    self.assertIn("38.00 km/h", chart)
    self.assertIn("31.11 km/h", chart)
    self.assertIn("32.48 km/h", chart)
