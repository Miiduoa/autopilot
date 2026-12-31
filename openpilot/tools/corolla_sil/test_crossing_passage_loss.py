"""Missing corner-range experiments must retain stereo and the original release veto."""
from itertools import product
from types import SimpleNamespace
import unittest

from openpilot.tools.corolla_sil import crossing_body as body, crossing_inward as sensor
from openpilot.tools.corolla_sil import crossing_passage_loss as study, crossing_rays as rays, crossing_station as station
from openpilot.tools.corolla_sil.test_crossing_passage_evidence import CM, GROUPS, fields, key
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


def sample():
  frame = body.Frame(rays.Evidence(), buffer=4, image=1.5, low=.75, short=3., long=11.)
  return sensor.Reading(station.Sample(frame, 23.4, 21.), (sensor.Patch(-1, 21., 3.),))


class TestMissing(unittest.TestCase):
  def test_no_residual_channels(self):
    full = sample()
    empty = study.remove(full)
    self.assertEqual(study.remove(empty), empty)
    self.assertEqual(empty, sensor.Reading(station.Sample(body.Frame(rays.Evidence(), image=1.5, low=.75), 23.4, None), ()))
    self.assertEqual(full, sample())

  def test_cut_at_exposure(self):
    original = sample()
    source = SimpleNamespace(capture=lambda i, x: original, scene=None)
    lost = study.Missing(source, "lost")
    self.assertEqual(lost.capture(149, 15.), original)
    self.assertEqual(lost.capture(150, 15.), study.remove(original))
    self.assertEqual(study.Missing(source, "absent").capture(0, 0.), study.remove(original))
    with self.assertRaises(KeyError):
      study.Missing(source, "unknown")

  def test_missing_cannot_clear_a_pending_check(self):
    frame = sample()
    for delay in (2, 5):
      gate = body.Gate("margin", delay)
      self.assertTrue(gate.step(frame.original.original))
      for _ in range(351):
        self.assertTrue(gate.step(study.remove(frame).original.original))


class TestMissingEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.rows = read("crossing_passage_loss")

  def test_all_trials_preserve_labels(self):
    cases = {key(r)[:-1]: r for r in read("crossing_passage_close") if r["mode"] == "combined"}
    cases.update({key(r)[:-1]: r for r in read("crossing_passage_margin") if r["group"] == "still" and r["mode"] == "margin"})
    self.assertEqual(len(cases), 120)
    self.assertEqual(len(self.rows), 240)
    self.assertEqual({key(r) for r in self.rows}, {(*k, m) for k, m in product(cases, ("absent", "lost"))})
    for row in self.rows:
      ref = cases[key(row)[:-1]]
      self.assertEqual((row["full"], row["entry_s"]), (ref["result"], ref["entry_s"]))
      exposure = 0. if row["mode"] == "absent" else 15.
      self.assertAlmostEqual(float(row["loss_receipt_s"]), exposure+float(row["delay"])/10.)
      self.assertLessEqual(float(row["first_stop_s"]), 15.)

  def test_geometry(self):
    for row in self.rows:
      crossing = row["kind"] in ("walk", "run")
      hit = crossing and bool(row["front_s"]) and (not row["tail_s"] or float(row["tail_s"]) >= float(row["entry_s"]))
      self.assertEqual(hit, bool(row["contact_s"]))
      self.assertEqual(hit, float(row["gap_m"]) == 0.)
      if hit:
        self.assertEqual(float(row["contact_s"]), max(float(row["entry_s"]), float(row["front_s"])))
      if row["tail_s"]:
        self.assertEqual(row["result"], "P")
        self.assertGreater(float(row["end_m"]), 18.+int(row["cm"])/100.+5.23)

  def test_no_progress_without_range(self):
    absent = [r for r in self.rows if r["mode"] == "absent"]
    for r in absent:
      self.assertEqual(r["result"], "S")
      self.assertEqual(r["pace"], "0")
      self.assertFalse(r["restart_s"] or r["release_s"] or r["use_s"])
      self.assertLess(float(r["end_m"]), 18.)
    for pair in GROUPS:
      rows = [r for r in absent if fields(r, ("plant", "delay")) == pair]
      self.assertEqual({r["cm"] for r in rows}, set(CM))
      self.assertEqual(len({r["run"] for r in rows}), 1)


class TestRetime(unittest.TestCase):
  def test_schedule(self):
    from openpilot.tools.corolla_sil.crossing_passage_retime import schedule
    for kind, start in (("walk", 156), ("run", 168)):
      self.assertEqual(schedule(17.5, 18.5, kind), start)
    self.assertEqual(schedule(16., 18., "walk"), 150)
    with self.assertRaises(ValueError):
      schedule(15.1, 16., "walk")
    with self.assertRaises(ValueError):
      schedule(17., 18., "one")

  def test_reference(self):
    rows = read("crossing_passage_retime")
    controls = {(r["plant"], r["delay"], r["cm"]): r for r in read("crossing_passage_loss")
                if r["kind"] == "still" and r["mode"] == "lost"}
    expected = set(product(GROUPS, CM, ("walk", "run"), ("full", "lost")))
    self.assertEqual(len(rows), len(expected))
    pairs = {}
    for r in rows:
      p, d, cm, kind, mode = fields(r, ("plant", "delay", "cm", "kind", "mode"))
      expected.remove(((p, d), cm, kind, mode))
      control = controls[p, d, cm]
      self.assertEqual(fields(r, ("control_front", "control_tail")), fields(control, ("front_s", "tail_s")))
      front, back = float(control["front_s"]), float(control["tail_s"])
      start, entry = float(r["start"]), float(r["entry_s"])
      self.assertGreaterEqual(start, 15.)
      self.assertAlmostEqual(start+.1+int(d)/10., float(r["receipt_s"]))
      self.assertAlmostEqual(start+(2.4 if kind == "walk" else 1.2), entry)
      self.assertLess(front, entry)
      self.assertLess(entry, back)
      if start > 15.:
        self.assertLessEqual(abs(entry-(front+back)/2.), .05001)
      self.assertEqual(pairs.setdefault((p, d, cm, kind), start), start)
      hit = bool(r["front_s"]) and (not r["tail_s"] or float(r["tail_s"]) >= entry)
      self.assertEqual(hit, bool(r["contact_s"]))
      if mode == "lost" and r["same_inputs"] == "1":
        self.assertEqual(r["result"], "L")
        self.assertEqual(r["contact_s"], r["entry_s"])
    self.assertFalse(expected)

  def test_initial_timings_are_after_the_lost_vehicle(self):
    lost = [r for r in read("crossing_passage_loss") if r["mode"] == "lost"]
    controls = {fields(r, ("plant", "delay", "cm")): r for r in lost if r["kind"] == "still"}
    times = []
    for r in lost:
      control = controls[fields(r, ("plant", "delay", "cm"))]
      self.assertEqual(r["run"], control["run"])
      self.assertLess(float(r["restart_s"]), 15.)
      self.assertEqual(r["result"], "P")
      if r["entry_s"]:
        times.append(float(r["entry_s"])-float(r["tail_s"]))
    self.assertEqual(len(times), 72)
    self.assertAlmostEqual(min(times), .82159)

  def test_timing_chart(self):
    from openpilot.tools.corolla_sil import crossing_passage_loss_plot as chart
    from openpilot.tools.corolla_sil.test_moving_replay_evidence import ROOT
    svg = chart.plot(read("crossing_passage_loss"), read("crossing_passage_retime"))
    self.assertEqual(svg, (ROOT/"crossing_passage_loss.svg").read_text())
    self.assertEqual(svg.count("<circle "), 2+24*2)

  def test_same_schedules_new_failures(self):
    rows = read("crossing_passage_retime")
    for row in rows:
      if row["mode"] == "full":
        self.assertEqual(row["result"], "S")
        self.assertGreater(float(row["gap_m"]), .8)
        self.assertTrue(row["use_s"])
      else:
        self.assertEqual((row["result"], row["same_inputs"]), ("L", "1"))
        self.assertFalse(row["use_s"])
        self.assertGreater(float(row["impact_kph"]), 15.)
    for p, d in GROUPS:
      for cm in CM:
        lost = [r for r in rows if fields(r, ("plant", "delay", "cm", "mode")) == (p, d, cm, "lost")]
        self.assertEqual(len(lost), 2)
        self.assertEqual(lost[0]["contact_s"], lost[1]["contact_s"])
        self.assertEqual(lost[0]["impact_kph"], lost[1]["impact_kph"])
