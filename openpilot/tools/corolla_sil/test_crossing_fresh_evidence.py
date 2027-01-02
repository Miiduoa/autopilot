"""Validate the R45 exported counterexamples without importing the vehicle simulator."""
from collections import Counter
from itertools import product
import unittest

from openpilot.tools.corolla_sil import crossing_fresh_plot as view
from openpilot.tools.corolla_sil.test_crossing_passage_evidence import GROUPS, CM, NEAR, WALK
from openpilot.tools.corolla_sil.test_crossing_restore_evidence import key, columns
from openpilot.tools.corolla_sil.test_moving_replay_evidence import ROOT, read

CASES = ("fixed", "sync", "repeat", "retag", "rebind", "short", "long", "scale")
RULES = ("clock", "pose", "copy")
BASE = tuple((*pair, cm, kind) for pair, cm, kind in product(GROUPS, CM, ("still", *WALK)))


def outcomes(rows):
  return Counter(r["result"] for r in rows)


def receipt(r):
  return 15.+int(r["delay"])/10.


class TestFreshEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.observations = read("crossing_fresh")
    cls.matches = read("crossing_fresh_witness")
    cls.odometer = read("crossing_fresh_wheel")
    cls.pauses = read("crossing_fresh_pause")
    cls.windows = read("crossing_fresh_window")
    cls.offsets = read("crossing_fresh_offset")

  def test_matrix(self):
    self.assertCountEqual(((key(r), r["fault"], r["rule"]) for r in self.observations),
                          product(BASE, ("clean", "repeat", "retag", "rebind"), RULES))
    self.assertCountEqual(((key(r), r["case"]) for r in self.odometer), product(BASE, CASES))
    self.assertCountEqual(((key(r), r["rule"]) for r in self.matches), product((k for k in BASE if k[-1] in WALK), RULES[1:]))
    extra = [(*pair, cm, "false") for pair, cm in product(GROUPS, CM)]
    self.assertCountEqual(((key(r), r["mode"]) for r in self.pauses),
                          [*product(BASE, ("visible", "hidden", "return")), *product(extra, ("hidden", "return"))])

  def test_against_saved_runs(self):
    guard = {(key(r), r["lost_frames"]): r for r in read("crossing_restore_guard")}
    stale = {key(r): r for r in read("crossing_restore_repeat") if r["fault"] == "stale"}
    for r in self.observations:
      k, rule, fault = key(r), r["rule"], r["fault"]
      self.assertEqual(r["start"], stale[k]["start"])
      if rule == "copy" or (rule == "pose" and fault == "retag"):
        continue
      if fault in ("clean", "repeat"):
        ref = guard[k, "0" if fault == "clean" else ""]
      else:
        ref = stale[k]
      self.assertEqual(columns(r), columns(ref))
      self.assertEqual((r["same_inputs"], r["motion_s"]), (ref["same_inputs"], ref["motion_s"]))
    measured = {(key(r), r["fault"]): r for r in self.observations if r["rule"] == "pose"}
    for r in self.odometer:
      case = r["case"]
      if case in ("sync", "repeat", "rebind"):
        self.assertEqual(columns(r), columns(measured[key(r), "clean" if case == "sync" else case]))

  def test_old_packets_until_contact(self):
    for r in self.observations+self.odometer:
      fault = r.get("case", r.get("fault"))
      end = float(r["contact_s"] or 35.)
      n = max(0, int(10*end+1e-8)-150-int(r["delay"])+1)
      limit = {"fixed": 0, "clean": 0, "sync": 0, "scale": 0, "short": 10, "long": 30}.get(fault, n)
      old, miss = int(r["stale"]), int(r["miss"])
      self.assertEqual(old, min(limit, n))
      self.assertTrue(0 <= miss <= old)
      self.assertEqual(old > miss, bool(r["caught_s"]))
      if old > miss:
        self.assertAlmostEqual(float(r["caught_s"]), receipt(r)+miss/10.)
      self.assertLessEqual(int(r["modified"]), int(r["gated"]))
      if r["change_s"]:
        self.assertLessEqual(float(r["first_s"]), float(r["change_s"]))
      if "post_bad" in r:
        self.assertEqual(int(r["post_bad"]), old-miss+int(r["post_false"]))
        self.assertEqual(bool(r["post_s"]), int(r["post_bad"]) != 0)
      if fault in ("short", "long"):
        self.assertAlmostEqual(float(r["resume_s"]), receipt(r)+(.1+limit/10.))
      else:
        self.assertEqual(r["resume_s"], "")

  def test_retag_and_rebind(self):
    for r in self.observations:
      fault, rule = r["fault"], r["rule"]
      if rule == "copy":
        self.assertEqual(r["reason"], "copy")
        self.assertLess(float(r["first_s"]), 1.)
        self.assertLess(float(r["change_s"]), 15.)
        self.assertEqual(r["result"], "S")
      else:
        self.assertEqual(r["false"], "0")
        if fault == "repeat":
          self.assertEqual((r["reason"], r["miss"]), ("time", "0"))
        elif fault == "retag" and rule == "pose":
          self.assertEqual((r["reason"], r["result"]), ("pose", "S"))
          self.assertLessEqual(int(r["miss"]), 2)
        else:
          self.assertEqual((r["miss"], r["reason"]), (r["stale"], ""))
    clean = [r for r in self.observations if (r["fault"], r["rule"]) == ("clean", "copy")]
    self.assertEqual(sum(int(r["false"]) for r in clean), 3085)
    self.assertTrue(all(r["stop2_s"] for r in clean))
    bad = [r for r in self.observations if (r["fault"], r["rule"]) == ("rebind", "pose")]
    self.assertEqual(outcomes(bad), {"F": 8, "L": 2, "S": 14, "P": 12})
    self.assertEqual(sum(int(r["miss"]) for r in bad), 5636)

  def test_matched_control_is_different_from_frozen_control(self):
    stale = {(key(r), r["rule"]): r for r in self.observations if r["fault"] == "rebind"}
    for r in self.matches:
      ref = stale[key(r), r["rule"]]
      for name in "start entry_s front_s result contact_s impact_kph".split():
        self.assertEqual(r[name], ref[name])
      self.assertEqual(r["channel"], "corner")
      self.assertAlmostEqual(float(r["first_s"]), receipt(r))
      self.assertLessEqual(float(r["first_s"]), float(r["input_s"]))
      if r["rule"] == "copy":
        self.assertLess(float(r["common_reject_s"]), float(r["first_s"]))
      elif r["result"] == "L":
        self.assertEqual(ref["same_inputs"], "1")
        self.assertLess(float(r["input_s"]), float(r["entry_s"]))
        self.assertEqual(float(r["impact_kph"]), 25.37646)
      else:
        self.assertFalse(r["common_reject_s"])
        self.assertAlmostEqual(float(r["input_s"])-float(r["entry_s"]), .1+int(r["delay"])/10.)

  def test_speed_startup_and_scale(self):
    windows = {name: [r for r in self.odometer if r["case"] == name] for name in CASES}
    for r in windows["fixed"]:
      self.assertEqual((r["last_bad"], r["result"], r["stop2_s"]), ("1", "S", ""))
      self.assertLess(float(r["end_m"]), 15.15)
    for r in windows["sync"]:
      self.assertEqual((r["false"], r["resets"], r["post_false"], r["modified"]), ("5", "1", "0", "0"))
      self.assertAlmostEqual(float(r["first_reset_s"])-float(r["first_s"]), .5)
    self.assertEqual(sum(int(r["post_false"]) for r in windows["scale"]), 652)
    self.assertEqual(sum(int(r["last_bad"]) for r in windows["scale"]), 5)
    self.assertEqual(outcomes(windows["rebind"]), {"F": 8, "L": 2, "S": 14, "P": 12})
    for case, stops in (("short", 0), ("long", 11)):
      controls = [r for r in windows[case] if r["kind"] == "still"]
      self.assertEqual(outcomes(controls), {"P": 12})
      self.assertEqual(sum(bool(r["stop2_s"]) for r in controls), stops)
      self.assertEqual(sum(bool(r["go2_s"]) for r in controls), stops)

  def test_pause_and_shift(self):
    for r in self.pauses:
      plant, delay, cm, kind = key(r)
      start = NEAR[GROUPS.index((plant, delay))][CM.index(cm)]/10.
      self.assertEqual(float(r["start"]), start)
      visible = r["mode"] == "visible"
      expected = "" if visible else str(round(start+.3+int(delay)/10., 1))
      self.assertEqual(r["return_s"], expected)
      self.assertEqual(r["cue_s"], "" if kind == "still" else expected)
      self.assertEqual(r["change_s"], r["cue_s"] if r["mode"] == "return" else "")
      if kind in WALK:
        self.assertAlmostEqual(float(r["entry_s"]), start+(3.4 if kind == "walk" else 2.2))
      else:
        self.assertFalse(r["entry_s"] or r["contact_s"])
        self.assertEqual(r["result"], "P")
        self.assertEqual(bool(r["stop2_s"]), kind == "false" and r["mode"] == "return")
    for mode, expected in (("visible", {"S": 24}), ("hidden", {"L": 24}), ("return", {"L": 14, "S": 10})):
      group = [r for r in self.pauses if r["kind"] in WALK and r["mode"] == mode]
      self.assertEqual(outcomes(group), expected)
      if mode == "return":
        self.assertEqual(sum(r["impact_kph"] == "0.0" for r in group), 9)
        self.assertEqual(sum(bool(r["go2_s"]) for r in group), 5)
        self.assertAlmostEqual(min(float(r["gap_m"]) for r in group if not r["contact_s"]), .01108)

  def test_no_credit_for_stopping_across_the_line(self):
    for r in self.observations+self.odometer+self.pauses+self.windows:
      end = float(r["contact_s"] or 35.)
      for label, value in r.items():
        if value and label.endswith("_s") and label != "entry_s":
          self.assertLessEqual(float(value), end+1e-5)
      if r["entry_s"]:
        entry = float(r["entry_s"])
        hit = bool(r["front_s"] and (not r["tail_s"] or float(r["tail_s"]) >= entry))
        self.assertEqual(bool(r["contact_s"]), hit)
        if hit:
          front = float(r["front_s"])
          self.assertAlmostEqual(end, max(front, entry), places=5)
          self.assertEqual(r["result"], "F" if front >= entry else "L")
          self.assertEqual(r["gap_m"], "0.0")
          self.assertEqual(r["impact_kph"], r["end_kph"])
        else:
          self.assertGreater(float(r["gap_m"]), 0.)
      if r["result"] == "S":
        self.assertEqual(float(r["end_kph"]), 0.)

  def test_repeat_hidden_and_return(self):
    controls = ("still", "false", "three")
    full = [(*pair, cm, kind) for pair, cm, kind in product(GROUPS, CM, (*controls, *WALK))]
    self.assertCountEqual(((key(r), r["mode"]) for r in self.windows), product(full, ("hidden", "return", "early", "confirm")))
    original = {(key(r), r["mode"]): r for r in self.pauses}
    for r in self.windows:
      mode, kind = r["mode"], r["kind"]
      if mode in ("hidden", "return") and kind != "three":
        ref = original[key(r), mode]
        for name in r.keys() & ref.keys():
          self.assertEqual(r[name], ref[name])
      if kind in controls:
        self.assertFalse(r["entry_s"] or r["contact_s"])
      else:
        self.assertAlmostEqual(float(r["entry_s"]), float(r["start"])+(3.4 if kind == "walk" else 2.2))

  def test_rendered_counts(self):
    self.assertEqual((ROOT/"crossing_fresh.svg").read_text(), view.plot(self.observations, self.pauses, self.windows, self.offsets))
    with self.assertRaises(ValueError):
      view.plot(self.observations, self.pauses, self.windows[1:], self.offsets)

  def test_alternative_receipt_times(self):
    for r in self.windows:
      origin = float(r["start"])+int(r["delay"])/10.
      kind = r["kind"]
      self.assertAlmostEqual(float(r["gone_s"]), origin+.1)
      self.assertEqual(bool(r["cue_s"]), kind != "still")
      if r["cue_s"]:
        self.assertAlmostEqual(float(r["cue_s"]), origin+.3)
      self.assertEqual(bool(r["confirm_s"]), kind in (*WALK, "three"))
      if r["confirm_s"]:
        self.assertAlmostEqual(float(r["confirm_s"]), origin+.5)
      change = {"hidden": "", "early": r["gone_s"], "return": r["cue_s"], "confirm": r["confirm_s"]}
      self.assertEqual(r["change_s"], change[r["mode"]])

  def test_cost_of_reacting_on_disappearance(self):
    expected = {"hidden": (24, 0, 0, 0), "early": (0, 2, 12, 12), "return": (14, 0, 12, 12), "confirm": (20, 0, 0, 12)}
    for mode, (hits, *stops) in expected.items():
      group = [r for r in self.windows if r["mode"] == mode]
      moving = [r for r in group if r["kind"] in WALK]
      self.assertEqual(outcomes(moving), Counter(L=hits, S=24-hits))
      for kind, count in zip(("still", "false", "three"), stops, strict=True):
        controls = [r for r in group if r["kind"] == kind]
        self.assertEqual(outcomes(controls), {"P": 12})
        self.assertEqual(sum(bool(r["stop2_s"]) for r in controls), count)
        self.assertEqual(sum(bool(r["go2_s"]) for r in controls), count)
      if mode == "early":
        self.assertTrue(all(not r["front_s"] and r["stop2_s"] and not r["go2_s"] for r in moving))
        self.assertAlmostEqual(min(float(r["gap_m"]) for r in moving), .08231)
      elif mode == "confirm":
        self.assertEqual(sum(r["impact_kph"] == "0.0" for r in moving), 16)

  def test_shifted_geometry_against_original_clearance(self):
    base = {(key(r), r["mode"]): r for r in self.windows+self.pauses if r["kind"] in WALK}
    expected = {(k, mode, str(n)) for k, mode in base for n in (0, 5, 10, 15, 20, 30, 40)}
    self.assertCountEqual(((key(r), r["mode"], r["nearer_cm"]) for r in self.offsets), expected)
    for r in self.offsets:
      original = base[key(r), r["mode"]]
      increase = int(r["nearer_cm"])/100.
      gap = max(0., float(original["gap_m"])-increase)
      self.assertAlmostEqual(float(r["gap_m"]), gap)
      self.assertEqual(r["entry_s"], original["entry_s"])
      self.assertEqual(r["result"], "S" if gap else "L")
      if not increase:
        for name in "gap_m result front_s impact_kph contact_s".split():
          self.assertEqual(r[name], original[name])
      if gap:
        self.assertFalse(r["contact_s"] or r["impact_kph"] or r["front_s"])
      else:
        self.assertEqual(r["contact_s"], r["entry_s"])
        self.assertLess(float(r["front_s"]), float(r["entry_s"]))
        self.assertEqual(r["impact_kph"], original["impact_kph"] or "0.0")

  def test_ten_centimetres_expose_six_contacts(self):
    early = [r for r in self.offsets if r["mode"] == "early" and r["contact_s"]]
    self.assertEqual(Counter(r["nearer_cm"] for r in early), {"10": 6, "15": 12, "20": 12, "30": 20, "40": 24})
    self.assertEqual({key(r) for r in early if r["nearer_cm"] == "10"},
                     {("slow", delay, cm, k) for delay, cm in (("2", "240"), ("2", "540"), ("5", "540")) for k in WALK})
    self.assertTrue(all(r["impact_kph"] == "0.0" for r in early))
