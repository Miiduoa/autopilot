"""Cross-check the published R43 synthetic passages independently of the compiled simulator."""
from collections import Counter, defaultdict
from itertools import product
import unittest

from openpilot.tools.corolla_sil import crossing_passage_plot as plot
from openpilot.tools.corolla_sil.test_moving_replay_evidence import ROOT, read

GROUPS = tuple(product(("nominal", "slow"), ("2", "5")))
CM = ("240", "540", "900")
NEAR = ((180, 210, 220), (182, 211, 203), (184, 213, 221), (187, 217, 205))
FAST = ((153, 159, 165), (154, 160, 166), (159, 165, 171), (163, 169, 175))
MODES = ("base", "keep", "twice")
WALK = ("walk", "run")
FIELDS = ("motion_s", "use_s", "room_m", "front_s", "entry_s", "tail_s", "result", "contact_s", "impact_kph", "gap_m", "end_m")


def key(row):
  return row["plant"], row["delay"], row["cm"], row.get("baseline", row.get("group")), float(row["start"]), row["kind"], row["mode"]


def matrix():
  for i, pair in enumerate(GROUPS):
    for j, cm in enumerate(CM):
      for mode in MODES:
        for base in ("guard", "roll"):
          yield *pair, cm, base, 0., "still", mode
        near = NEAR[i][j]
        for kind in ("one", "two", "retreat"):
          yield *pair, cm, "roll", near/10., kind, mode
        for kind in WALK:
          for step in (range(150+j*30, 211+j*30, 10) if i == 0 else (near,)):
            yield *pair, cm, "roll", step/10., kind, mode
          for step in (FAST[i][j]-5, FAST[i][j]):
            yield *pair, cm, "guard", step/10., kind, mode


def group(rows, **matches):
  return [r for r in rows if all(r[k] == v for k, v in matches.items())]


def fields(r, keys):
  return tuple(r[k] for k in keys)


def ticks(r):
  result = set()
  for span in r["spans"].split("|") if r["spans"] else ():
    a, b = (round(float(x)*10.) for x in span.split("-"))
    if not 115 <= a <= b <= 305 or a in result:
      raise ValueError("Off-grid or overlapping range")
    result.update(range(a, b+1))
  return result


class TestPassageEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.rows = read("crossing_passage")
    cls.runs = {key(r): r for r in cls.rows}
    cls.response = read("crossing_passage_response")
    cls.speed = read("crossing_passage_speed")
    cls.margin = read("crossing_passage_margin")
    cls.compare = {key(r): r for r in cls.margin}
    cls.spans = read("crossing_passage_spans")

  def test_cases_and_reuse(self):
    self.assertEqual(len(self.rows), 504)
    self.assertEqual(Counter(map(key, self.rows)), Counter(matrix()))
    for rows in (self.rows, self.margin):
      paths = defaultdict(set)
      for r in rows:
        paths[r["plant"], r["delay"], r["mode"] if "group" in r else ""].add(int(r["run"]))
      for z in paths.values():
        self.assertEqual(z, set(range(1, len(z)+1)))

  def test_r42(self):
    checked = 0
    for table in ("crossing_pace_late", "crossing_pace_response"):
      for r in read(table):
        if r["mode"] != "roll" or (table.endswith("response") and r["mps"] != "0.0"):
          continue
        kind = {"": "still", "0.0": "one", "1.5": "walk", "3.0": "run"}[r["mps"]]
        current = self.runs["nominal", "2", r["cm"], "roll", float(r["start"] or 0), kind, "base"]
        names = [k for k in FIELDS if k in r]
        self.assertEqual(fields(current, names), fields(r, names))
        checked += 1
    self.assertEqual(checked, 48)

  def test_geometry(self):
    for r in self.rows+self.margin:
      moving = r["kind"] in WALK
      start = float(r["start"])
      near = 18.+int(r["cm"])/100.
      if moving:
        self.assertAlmostEqual(float(r["entry_s"]), start+(2.4 if r["kind"] == "walk" else 1.2))
      else:
        self.assertFalse(r["entry_s"])
      if start:
        for name in ("motion_s", "use_s"):
          if r[name]:
            self.assertGreaterEqual(float(r[name])+1e-6, start+.1+int(r["delay"])/10.)
      hit = moving and bool(r["front_s"]) and (not r["tail_s"] or float(r["tail_s"]) >= float(r["entry_s"]))
      self.assertEqual(hit, bool(r["contact_s"]))
      self.assertEqual(hit, float(r["gap_m"]) == 0.)
      self.assertEqual(hit, bool(r["impact_kph"]))
      self.assertEqual(bool(r["tail_s"]), r["result"] == "P")
      if hit:
        first, enter = float(r["front_s"]), float(r["entry_s"])
        self.assertEqual(float(r["contact_s"]), max(first, enter))
        self.assertEqual(r["result"], "L" if first < enter else "F")
        self.assertEqual(r["end_kph"], r["impact_kph"])
        self.assertTrue(near-1e-5 <= float(r["end_m"]) <= near+5.23001)
      if r["positive_s"]:
        self.assertLessEqual(float(r["front_s"]), float(r["positive_s"]))
        self.assertLessEqual(float(r["positive_s"]), float(r["tail_s"] or r["contact_s"] or 35))

  def test_hold_after_first_use(self):
    for r in self.rows:
      base = self.runs[(*key(r)[:-1], "base")]
      self.assertEqual(fields(r, FIELDS[:4]), fields(base, FIELDS[:4]))
      self.assertLessEqual(int(r["changed"]), int(r["held"]))
      self.assertEqual(bool(r["hold_s"]), int(r["held"]) > 0)
      self.assertEqual(bool(r["change_s"]), int(r["changed"]) > 0)
      if r["change_s"]:
        self.assertTrue(float(r["hold_s"]) <= float(r["change_s"]) <= float(r["contact_s"] or 35))
      else:
        self.assertEqual(fields(r, FIELDS), fields(base, FIELDS))
      if r["hold_s"]:
        self.assertNotEqual(r["mode"], "base")
        self.assertTrue(float(r["use_s"]) < float(r["front_s"]) <= float(r["hold_s"]))
        if r["mode"] == "twice":
          self.assertTrue(float(r["motion_s"]) < float(r["qualified_s"]) < float(r["front_s"]))

  def test_non_crossing_controls(self):
    for r in self.rows:
      if r["kind"] == "still":
        self.assertFalse(r["change_s"] or r["use_s"])
        self.assertEqual(r["result"], "P")
      if r["kind"] == "one":
        self.assertFalse(r["qualified_s"])
        self.assertEqual(r["result"], "S" if r["mode"] == "keep" else "P")
    for mode in MODES:
      old = [r for r in group(self.rows, plant="nominal", delay="2", baseline="roll", mode=mode) if r["kind"] in WALK]
      self.assertEqual(len(old), 42)
      self.assertEqual(sum(bool(r["contact_s"]) for r in old), 9)

  def test_new_side_impact(self):
    original, keep, twice = (self.runs["slow", "5", "240", "guard", 15.8, "walk", m] for m in MODES)
    self.assertLess(float(original["tail_s"]), float(original["entry_s"]))
    self.assertEqual(keep["run"], twice["run"])
    self.assertEqual(fields(keep, ("result", "contact_s", "impact_kph")), ("L", "18.2", "10.38233"))

  def test_response_times(self):
    expected = set(product(CM, (*WALK, "one", "two"), MODES))
    self.assertEqual(len(self.response), len(expected))
    for r in self.response:
      cm, kind, mode = fields(r, ("cm", "kind", "mode"))
      expected.remove((cm, kind, mode))
      stamp = NEAR[0][CM.index(cm)]/10.
      self.assertAlmostEqual(float(r["receipt_s"]), stamp+.3)
      ref = self.runs["nominal", "2", cm, "roll", stamp, kind, mode]
      base = self.runs["nominal", "2", cm, "roll", stamp, kind, "base"]
      names = ("front_s", "positive_s", "tail_s", "impact_kph", "contact_s")
      self.assertEqual(fields(ref, names), fields(r, names))
      end = min(float(u["contact_s"] or 35.) for u in (ref, base))
      a, b, c = fields(r, ("new_target_s", "new_pcm_s", "new_speed_s"))
      for t in (a, b, c):
        if t:
          self.assertTrue(float(ref["change_s"]) <= float(t) <= end)
      if c:
        self.assertLess(float(b), float(c))
      if cm == "240":
        samples = group(self.speed, kind=kind, mode=mode)
        self.assertEqual([float(s["t"]) for s in samples], [j/20. for j in range(360, 1+round(20*min(21.5, end)))])
        for s in samples:
          self.assertEqual(float(s["past_m"]) >= 0., float(s["t"]) >= float(r["front_s"]))
        if r["contact_s"]:
          self.assertEqual(samples[-1]["kph"], r["impact_kph"])

  def test_approach_matrix(self):
    self.assertEqual(len(self.margin), 192)
    self.assertEqual(len(self.compare), 192)
    for i, pair in enumerate(GROUPS):
      for j, cm in enumerate(CM):
        near = NEAR[i][j]/10.
        subset = group(self.margin, plant=pair[0], delay=pair[1], cm=cm)
        aligned = {float(r["start"]) for r in group(subset, group="aligned")}
        self.assertEqual(len(aligned), 1)
        for mode in ("roll", "margin"):
          for tag, start, kinds in (("still", 0., ("still",)), ("one", near, ("one",)), ("fixed", near, WALK),
                                    ("later", near+1., WALK), ("aligned", min(aligned), WALK)):
            for kind in kinds:
              r = self.compare[*pair, cm, tag, start, kind, mode]
              if mode == "roll":
                self.assertFalse(r["change_s"])
                if tag in ("still", "one", "fixed"):
                  ref = self.runs[*pair, cm, "roll", start, kind, "base"]
                  self.assertEqual(fields(r, FIELDS), fields(ref, FIELDS))
              elif tag == "aligned":
                self.assertTrue(0. < float(r["receipt_room_m"]) <= .45)
              if tag == "still":
                self.assertEqual(r["result"], "P")

  def test_probes(self):
    limits = {(r["plant"], r["delay"], r["cm"], r["mode"], r["mps"]): r for r in self.spans}
    self.assertEqual(len(limits), 48)
    self.assertEqual(len(self.spans), 48)
    old = {fields(r, ("plant", "delay", "cm", "mode", "mps")): r for r in read("crossing_pace_envelope")}
    for k, r in limits.items():
      self.assertEqual(int(r["lag"]), len(ticks(r)))
      self.assertEqual(r["tested"], "191")
      p, d, cm, m, _ = k
      st = self.compare[p, d, cm, "still", 0., "still", m]
      self.assertEqual(fields(st, ("front_s", "tail_s")), fields(r, ("front_s", "tail_s")))
      if m == "roll":
        cols = ("lag", "spans", "tail_s", "tested")
        self.assertEqual(fields(r, cols), fields(old[k], cols))
    for r in self.margin:
      if r["kind"] not in WALK:
        self.assertFalse(r["lag"])
        continue
      speed = "1.5" if r["kind"] == "walk" else "3.0"
      point = limits[*fields(r, ("plant", "delay", "cm", "mode")), speed]
      excluded = round(float(r["start"])*10.) in ticks(point)
      self.assertEqual(r["lag"], str(int(excluded)))
      if excluded:
        self.assertTrue(r["contact_s"])

  def test_svg(self):
    self.assertEqual(plot.traces(self.speed, self.response), (ROOT/"crossing_passage.svg").read_text())
    self.assertEqual(plot.grid(self.spans, self.margin), (ROOT/"crossing_passage_margin.svg").read_text())

  def test_matched_losses(self):
    shared, added, avoided = Counter(), Counter(), Counter()
    for r in self.margin:
      if r["mode"] != "margin" or r["kind"] not in WALK:
        continue
      before = self.compare[(*key(r)[:-1], "roll")]
      if before["contact_s"] and r["contact_s"]:
        shared[r["group"]] += 1
        self.assertLess(float(r["impact_kph"]), float(before["impact_kph"]))
      elif before["contact_s"]:
        avoided[r["group"]] += 1
        self.assertEqual(fields(r, ("plant", "result")), ("nominal", "S"))
      elif r["contact_s"]:
        added[r["group"]] += 1
        self.assertEqual(fields(r, ("kind", "result", "lag")), ("walk", "L", "1"))
    self.assertEqual(shared, {"fixed": 12, "aligned": 24, "later": 18})
    self.assertEqual(added, {"later": 6})
    self.assertEqual(avoided, {"fixed": 12})

  def test_faster_crossing_both_losses(self):
    for mode in MODES:
      runs = [r for r in group(self.rows, baseline="guard", mode=mode) if r["kind"] in WALK]
      self.assertEqual(len(runs), 48)
      losses = []
      for r in runs:
        before = self.runs[(*key(r)[:-1], "base")]
        if before["contact_s"]:
          self.assertTrue(r["contact_s"])
        elif r["contact_s"]:
          losses.append((r["plant"], r["delay"], r["cm"], r["kind"], r["start"]))
      self.assertEqual(losses, [] if mode == "base" else [
        ("nominal", "2", "240", "walk", "14.8"), ("slow", "5", "240", "walk", "15.8")])

  def test_coincident_timestamps_are_not_prior_effects(self):
    coincide = []
    for r in self.rows:
      if r["change_s"] and r["change_s"] == r["contact_s"]:
        coincide.append(r)
        original = self.runs[(*key(r)[:-1], "base")]
        self.assertEqual(fields(r, FIELDS), fields(original, FIELDS))
    self.assertEqual(Counter(r["mode"] for r in coincide), {"keep": 5, "twice": 5})
    simultaneous = [r for r in self.margin if r["positive_s"] and r["positive_s"] == r["contact_s"]]
    self.assertEqual([key(r) for r in simultaneous], [("slow", "2", "540", "aligned", 21.6, "run", "margin")])

  def test_later_motion_observed_separately(self):
    counts = Counter()
    for r in group(self.margin, group="later", mode="roll"):
      first = float(r["start"])+.1+int(r["delay"])/10.
      if r["motion_s"]:
        counts["late" if float(r["motion_s"]) > first+1e-6 else "same"] += 1
      else:
        counts["undetected"] += 1
    self.assertEqual(counts, {"same": 6, "late": 3, "undetected": 15})
