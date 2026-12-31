"""Independent coverage and physical consistency checks for the restart study. No vehicle or SIL imports."""
from collections import Counter
from itertools import product
import unittest

from openpilot.tools.corolla_sil import crossing_pace_plot as plot
from openpilot.tools.corolla_sil.test_crossing_inward_evidence import PLANTS, LAGS, PREVIOUS, EXTRA, STILL, FAST, key
from openpilot.tools.corolla_sil.test_moving_replay_evidence import ROOT, read

CM = (240, 300, 540, 720, 900)
MODES = ("guard", "pause", "roll")
SPEEDS = ("1.5", "3.0")
OLD = (115, 125, 135, 145)
NEW = (155, 165)
CASES = PREVIOUS+EXTRA+tuple(f"z{cm}_{start}" for cm, start in product(CM, NEW))
LATE = {240: 15, 540: 18, 900: 21}


def window_key(r):
  return r["plant"], r["delay"], int(r["cm"]), r["mps"], r["mode"]


def ticks(s, last=215):
  samples = []
  if s:
    for piece in s.split("|"):
      a, b = (round(float(x)*10) for x in piece.split("-"))
      if a > b or a < 115 or b > last or (samples and samples[-1]+1 >= a):
        raise ValueError("Unordered or merged span")
      samples.extend(range(a, b+1))
  return samples


class TestPaceEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.rows = read("crossing_pace")
    cls.lookup = {key(r): r for r in cls.rows}
    cls.late = read("crossing_pace_late")
    cls.other = {(int(r["cm"]), r["start"], r["mps"], r["mode"]): r for r in cls.late}
    cls.windows = read("crossing_pace_window")
    cls.witness = read("crossing_pace_examples")

  def test_all_pairs(self):
    self.assertEqual(len(self.rows), 660)
    self.assertEqual(set(self.lookup), set(product(PLANTS, LAGS, CASES, MODES)))
    for p, d in product(PLANTS, LAGS):
      runs = {int(r["run"]) for r in self.rows if key(r)[:2] == (p, d)}
      self.assertEqual(runs, set(range(1, max(runs)+1)))
      for mode in MODES:
        a = self.lookup[p, d, "reverse", mode]
        b = self.lookup[p, d, "substitute", mode]
        self.assertEqual(a["run"], b["run"])
        self.assertFalse(a["contact_s"])
        if a["result"] == "P":
          self.assertTrue(b["contact_s"])

  def test_unchanged_reference(self):
    previous = [r for r in read("crossing_inward") if r["mode"] == "guard"]
    self.assertEqual(len(previous), 180)
    for r in previous:
      after = self.lookup[key(r)]
      for f in (r.keys() & after.keys()) - {"run"}:
        self.assertEqual(after[f], r[f], (key(r), f))

  def test_eligible_forecasts(self):
    for r in self.rows:
      p, d, name, mode = key(r)
      self.assertEqual(bool(int(r["changed"])), bool(r["change_s"]))
      self.assertEqual(bool(int(r["paced"])), bool(r["pace_kph"]))
      self.assertEqual(bool(r["use_s"]), bool(r["room_m"]))
      self.assertEqual(bool(r["use_s"]), bool(r["use_kph"]))
      if mode != "roll":
        self.assertEqual(int(r["paced"]), 0)
      else:
        self.assertLessEqual(int(r["changed"]), int(r["paced"]))
      if mode == "guard":
        self.assertFalse(r["change_s"])
      if not r["change_s"]:
        for f in ("result", "gap_m", "contact_s", "impact_kph", "end_m", "tail_s", "decel"):
          self.assertEqual(r[f], self.lookup[p, d, name, "guard"][f])
      if r["go2_s"]:
        self.assertGreater(float(r["go2_s"]), float(r["stop2_s"]))
      for f in ("change_s", "start_s", "motion_s", "outward_s", "use_s", "stop2_s", "go2_s", "tail_s"):
        if r[f]:
          self.assertLessEqual(float(r[f]), float(r["contact_s"] or 25)+1e-5)
      if name.startswith("z"):
        cm, start = map(int, name[1:].split("_"))
        if r["motion_s"]:
          self.assertTrue(start)
          self.assertGreaterEqual(float(r["motion_s"]), (start+1+int(d))/10.)
        if r["use_s"]:
          self.assertLessEqual(18.+cm/100.-float(r["room_m"]), float(r["end_m"])+1e-5)

  def check_contact(self, r, cm, entry):
    edge = 18.+cm/100.
    distance = float(r["end_m"])
    self.assertIn(r["result"], ("F", "L", "P", "S", "U"))
    self.assertEqual(r["result"] == "P", bool(r["tail_s"]))
    self.assertEqual(r["result"] in ("F", "L"), bool(r["contact_s"]))
    self.assertEqual(bool(r["contact_s"]), bool(r["impact_kph"]))
    if r["contact_s"]:
      self.assertIsNotNone(entry)
      self.assertGreaterEqual(float(r["contact_s"]), entry-1e-5)
      self.assertEqual(float(r["gap_m"]), 0.)
      self.assertGreaterEqual(float(r["impact_kph"]), 0.)
      if r["result"] == "L":
        self.assertAlmostEqual(float(r["contact_s"]), entry, places=4)
        self.assertTrue(edge-1e-5 <= distance <= edge+5.23001)
      else:
        self.assertAlmostEqual(distance, edge, places=4)
    elif r["result"] == "P":
      self.assertGreater(distance, edge+5.23)
    else:
      self.assertLessEqual(distance, edge+5.23)

  def test_first_contact(self):
    for r in self.rows:
      name = r["scene"]
      if name.startswith("z"):
        cm, start = map(int, name[1:].split("_"))
        entry = start/10.+2.4 if start else None
      elif name in FAST:
        cm = int(name[-2:])*10
        entry = 14.7 if cm == 540 else 15.7
      else:
        cm, entry = 540, None if name in STILL else 13.9
      self.check_contact(r, cm, entry)

  def test_window_correspondence(self):
    groups = {window_key(r): r for r in self.windows}
    self.assertEqual(len(self.windows), 120)
    self.assertEqual(set(groups), set(product(PLANTS, LAGS, CM, SPEEDS, MODES)))
    count = Counter()
    for (p, d, cm, speed, mode), r in groups.items():
      self.assertEqual(int(r["tested"]), 101)
      samples = ticks(r["spans"])
      self.assertEqual(len(samples), int(r["limited"]))
      self.assertEqual(int(r["instant"])+int(r["added"]), len(samples))
      self.assertTrue(0 <= int(r["instant"]) <= len(samples))
      count[mode, speed, "instant"] += int(r["instant"])
      count[mode, speed, "limited"] += len(samples)
      if speed == "1.5":
        matched = {s: f"z{cm}_{s}" for s in OLD+NEW}
      elif cm in (240, 540, 900):
        matched = {135 if cm == 540 else 145: f"run{cm//10}"}
      else:
        matched = {}
      hits = {s for s, name in matched.items() if self.lookup[p, d, name, mode]["contact_s"]}
      constrained = set(matched) & set(samples)
      self.assertTrue(constrained <= hits)
      self.assertEqual((int(r["matched"]), int(r["matched_hits"]), int(r["matched_limited"])),
                       (len(matched), len(hits), len(constrained)))
    self.assertEqual(sum(int(r["tested"]) for r in self.windows), 12120)
    self.assertEqual(sum(int(r["matched"]) for r in self.windows), 396)
    self.assertEqual([count["guard", speed, kind] for speed, kind in product(SPEEDS, ("instant", "limited"))], [0, 0, 136, 154])

  def test_examples_from_physics(self):
    expected = {window_key(r): ticks(r["spans"]) for r in self.windows if r["spans"]}
    self.assertEqual(len(self.witness), len(expected))
    self.assertEqual({window_key(r) for r in self.witness}, set(expected))
    for r in self.witness:
      k = window_key(r)
      p, d, cm, speed, _ = k
      stamp = round(float(r["start_s"])*10)
      self.assertIn(stamp, expected[k])
      first = (stamp+int(d)+1)/10.
      self.assertEqual(float(r["receipt_s"]), first)
      entry = stamp/10.+3.6/float(speed)
      self.assertAlmostEqual(float(r["entry_s"]), entry)
      gain, lag = (1., .05) if p == "nominal" else (.92, .15)
      self.assertIn(round(float(r["effect_s"])-first, 2), (0., lag))
      edge = 18.+cm/100.
      for time, pos, speed_field, stop, rear, flag in (
          ("receipt_s", "x_m", "kph", "stop_m", "rear_m", "instant"),
          ("effect_s", "effect_m", "effect_kph", "stop2_m", "rear2_m", "limited")):
        t = entry-float(r[time])
        x, v = float(r[pos]), float(r[speed_field])/3.6
        self.assertAlmostEqual(float(r[stop]), edge-x-v*v/(7.*gain), delta=2e-5)
        self.assertAlmostEqual(float(r[rear]), x+v*t+gain*t*t-edge-5.23, delta=2e-5)
        self.assertEqual(int(r[flag]), int(max(float(r[stop]), float(r[rear])) < 0.))
      self.assertEqual(r["limited"], "1")

  def test_late_timing_and_geometry(self):
    self.assertEqual(len(self.late), 135)
    self.assertEqual(len(self.other), 135)
    for cm, first in LATE.items():
      for mode in MODES:
        control = self.other[cm, "", "", mode]
        self.assertEqual(control["result"], "P")
        front, tail = float(control["front_s"]), float(control["tail_s"])
        self.assertTrue(front < tail <= 35.)
        for start, speed in product(range(first, first+7), SPEEDS):
          r = self.other[cm, f"{start:.1f}", speed, mode]
          receipt = start+.3
          self.assertEqual(float(r["receipt_s"]), receipt)
          entry = start+3.6/float(speed)
          self.assertAlmostEqual(float(r["entry_s"]), entry)
          self.check_contact(r, cm, entry)
          self.assertEqual(int(r["limited"]), int(max(float(r["stop2_m"]), float(r["rear2_m"])) < 0.))
          if r["limited"] == "1":
            self.assertTrue(r["contact_s"])
          if tail < receipt:
            self.assertEqual(r["tail_s"], control["tail_s"])
          if front < receipt:
            self.assertEqual(r["front_s"], control["front_s"])
          if r["motion_s"]:
            self.assertGreaterEqual(float(r["motion_s"]), receipt)

  def test_chart_recomputed_from_rows(self):
    self.assertEqual(plot.graphic(self.rows, self.late), (ROOT/"crossing_pace.svg").read_text())
    with self.assertRaises(ValueError):
      plot.graphic(self.rows, self.late[:-1])
    with self.assertRaises(ValueError):
      plot.graphic(self.rows+self.rows[:1], self.late)

  def test_later_entries_replace_previous_failures(self):
    self.assertEqual(len({r["run"] for r in self.late}), 19)
    for mode, counts in (("guard", {"P": 41, "L": 1}), ("pause", {"P": 39, "L": 1, "S": 2}),
                         ("roll", {"P": 19, "S": 14, "L": 9})):
      self.assertEqual(Counter(r["result"] for r in self.late if r["mode"] == mode and r["start"]), counts)
    for index, (cm, first) in enumerate(((240, 18), (540, 21), (900, 22))):
      for speed in SPEEDS:
        side = self.other[cm, f"{first:.1f}", speed, "roll"]
        self.assertEqual(side["result"], "L")
        self.assertEqual(side["motion_s"], side["use_s"])
        self.assertGreater(float(side["stop2_m"]), 0.)
      runner = self.other[cm, f"{first+1:.1f}", "3.0", "roll"]
      self.assertFalse(runner["use_s"])
      self.assertEqual(runner["limited"], "1")
      self.assertGreater(float(runner["impact_kph"]), 8.)
      if index == 0:
        self.assertEqual(self.other[cm, "15.0", "3.0", "guard"]["result"], "L")
        self.assertEqual(self.other[cm, "16.0", "3.0", "pause"]["result"], "L")

  def test_full_grid_spans(self):
    old = {window_key(r): r for r in self.windows}
    full = read("crossing_pace_envelope")
    self.assertEqual(len(full), 120)
    self.assertEqual({window_key(r) for r in full}, set(old))
    for r in full:
      k = window_key(r)
      sample = ticks(r["spans"], last=305)
      self.assertEqual(191, int(r["tested"]))
      self.assertEqual(len(sample), int(r["lag"]))
      self.assertEqual(sum(x > 215 for x in sample), int(r["late_ticks"]))
      self.assertTrue(0 <= int(r["instant"]) <= int(r["limited"]) <= len(sample))
      self.assertLess(float(r["tail_s"]), 30.5)
      self.assertTrue(set(ticks(old[k]["spans"])) <= set(sample))
      self.assertEqual(r["short_hits"], old[k]["matched_hits"])
      self.assertGreaterEqual(int(r["short_lag"]), int(old[k]["matched_limited"]))
      if sample:
        self.assertLess(sample[-1]/10., float(r["tail_s"]))
      before = self.lookup[k[0], k[1], f"z{k[2]}_0", k[4]]
      if float(r["tail_s"]) <= 25.:
        self.assertEqual(r["tail_s"], before["tail_s"])
      else:
        self.assertEqual(before["result"], "U")

  def test_individual_impact_bounds(self):
    full = {window_key(r): r for r in read("crossing_pace_envelope")}
    actual = {}
    for r in self.rows:
      name = r["scene"]
      if not r["contact_s"]:
        continue
      if name.startswith("z"):
        cm, stamp = map(int, name[1:].split("_"))
        speed = "1.5"
      elif name in ("run24", "run54", "run90"):
        cm = int(name[-2:])*10
        speed, stamp = "3.0", 135 if cm == 540 else 145
      else:
        continue
      actual[(r["plant"], r["delay"], cm, speed, r["mode"]), stamp, "short"] = r
    for r in self.late:
      if r["contact_s"]:
        actual[("nominal", "2", int(r["cm"]), r["mps"], r["mode"]), round(10*float(r["start"])), "late"] = r
    hits = Counter()
    limits = Counter()
    for r in read("crossing_pace_contacts"):
      k, origin, stamp = window_key(r), r["source"], round(10*float(r["start_s"]))
      record = actual.pop((k, stamp, origin))
      self.assertEqual(r["contact_s"], record["contact_s"])
      self.assertEqual(r["kph_at_contact"], record["impact_kph"])
      self.assertEqual(int(r["lag"]), int(stamp in ticks(full[k]["spans"], last=305)))
      self.assertLessEqual(int(r["limited"]), int(r["lag"]))
      gap = 18.+k[2]/100.-float(r["effect_m"])
      self.assertAlmostEqual(gap-float(r["min_m"]), float(r["stop3_m"]), delta=2e-5)
      self.assertAlmostEqual(float(r["max_m"])-gap-5.23, float(r["rear3_m"]), delta=2e-5)
      self.assertEqual(max(float(r["stop3_m"]), float(r["rear3_m"])) < 0., r["lag"] == "1")
      hits[k, origin] += 1
      limits[k, origin] += int(r["lag"])
    self.assertFalse(actual)
    for k, r in full.items():
      for source in ("short", "late"):
        self.assertEqual(int(r[f"{source}_hits"]), hits[k, source])
        self.assertEqual(int(r[f"{source}_lag"]), limits[k, source])

  def test_delayed_tradeoffs_and_low_visibility(self):
    for mode in ("roll", "pause"):
      self.assertEqual(self.lookup["nominal", "2", "z240_145", mode]["result"], "S")
    self.assertEqual(self.lookup["nominal", "2", "z240_145", "guard"]["impact_kph"], "8.35367")
    self.assertEqual(self.lookup["nominal", "2", "z300_155", "guard"]["result"], "P")
    self.assertEqual(self.lookup["nominal", "2", "z300_155", "pause"]["impact_kph"], "4.52844")
    self.assertEqual(self.lookup["nominal", "2", "z300_155", "roll"]["result"], "S")
    for p, d, mode in product(PLANTS, LAGS, MODES):
      self.assertEqual(self.lookup[p, d, "low", mode]["result"], "F")
      self.assertEqual(self.lookup[p, d, "substitute", mode]["result"], "F")

  def test_response_and_false_return(self):
    records = read("crossing_pace_response")
    self.assertEqual(len(records), 18)
    index = {(int(r["cm"]), r["mps"], r["mode"]): r for r in records}
    self.assertEqual(len(index), 18)
    self.assertEqual(len({(r["mode"], r["run"]) for r in records}), 14)
    for cm, start, lost in ((240, "18.0", .2), (540, "21.0", .08), (900, "22.0", .16)):
      for speed in (*SPEEDS, "0.0"):
        a = index[cm, speed, "roll"]
        b = index[cm, speed, "close"]
        for r in (a, b):
          self.assertEqual(r["start"], start)
          self.assertAlmostEqual(float(r["use_s"]), float(start)+.3)
          self.assertEqual(r["target_s"], r["use_s"])
          self.assertEqual(r["request_s"], r["use_s"])
          self.assertTrue(float(r["use_s"]) <= float(r["pcm_s"]) < float(r["deceleration_s"]) < float(r["front_s"]))
          self.assertAlmostEqual(float(r["loss_s"])-float(r["use_s"]), lost)
          self.assertLessEqual(float(r["front_s"]), float(r["release_s"]))
          self.assertLess(float(r["ahead_m"]), .5)
        for f in ("ahead_m", "vEgo", "speed_mps", "loss_s", "pcm_s"):
          self.assertEqual(a[f], b[f])
        self.assertGreater(float(a["forecast"]), float(b["forecast"]))
        self.assertEqual(float(b["forecast"]), -3.)
        self.assertGreater(float(b["peak_decel"]), float(a["peak_decel"]))
        if speed == "0.0":
          self.assertEqual((a["result"], b["result"]), ("P", "P"))
          self.assertGreater(float(b["tail_s"]), float(a["tail_s"]))
        else:
          self.assertEqual((a["result"], b["result"]), ("L", "L"))
          self.assertEqual(a["contact_s"], b["contact_s"])
          self.assertGreater(float(a["impact_kph"]), float(b["impact_kph"]))
          old = self.other[cm, start, speed, "roll"]
          for k in ("result", "contact_s", "impact_kph", "end_m", "front_s", "use_s"):
            self.assertEqual(a[k], old[k])

  def test_counts_and_pairing(self):
    self.assertEqual(len({(r["plant"], r["delay"], r["run"]) for r in self.rows}), 430)
    self.assertEqual({m: plot.summary(self.lookup, m) for m in MODES},
                     {"guard": [4, 10, 2, 8, 18, 0], "pause": [0, 14, 0, 8, 21, 0], "roll": [0, 0, 0, 8, 24, 14]})
    for mode, expected in (("pause", (12, 10)), ("roll", (16, 0))):
      changed = Counter()
      for k, old in self.lookup.items():
        if k[-1] != "guard":
          continue
        new = self.lookup[*k[:-1], mode]
        changed[bool(old["contact_s"]), bool(new["contact_s"])] += 1
      self.assertEqual((changed[True, False], changed[False, True]), expected)
    full = read("crossing_pace_envelope")
    for mode, expected in (("guard", (3, 196)), ("pause", (3, 196)), ("roll", (170, 445))):
      self.assertEqual(tuple(sum(int(r["lag"]) for r in full if r["mode"] == mode and r["mps"] == s) for s in SPEEDS), expected)


if __name__ == "__main__":
  unittest.main()
