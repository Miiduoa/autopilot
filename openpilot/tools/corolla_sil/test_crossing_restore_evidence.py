"""Independent timing and counterexample checks for R44. No compiled vehicle dependencies."""
from collections import Counter
from itertools import product
import unittest

from openpilot.tools.corolla_sil import crossing_restore_plot as view
from openpilot.tools.corolla_sil.test_crossing_passage_evidence import CM, GROUPS, WALK
from openpilot.tools.corolla_sil.test_moving_replay_evidence import ROOT, read


def key(r):
  return r["plant"], r["delay"], r["cm"], r["kind"]


def columns(r):
  return tuple(r[k] for k in ("start", "entry_s", "result", "impact_kph", "gap_m", "end_m", "end_kph",
                              "front_s", "positive_s", "use_s", "room_m", "tail_s", "stop2_s", "go2_s", "contact_s"))


class TestRestoreEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.base = read("crossing_restore")
    cls.guard = read("crossing_restore_guard")
    cls.repeat = read("crossing_restore_repeat")
    cls.late = read("crossing_restore_late")
    cls.prior = {(key(r), r["mode"]): r for r in read("crossing_passage_retime")}

  def test_paired_matrix_and_previous_round(self):
    grid = {((*pair, cm, k), n) for pair, cm, k, n in product(GROUPS, CM, (*WALK, "still"), ("0", "5", "10", "15", "20", "25", "30", ""))}
    for group in (self.base, self.guard):
      self.assertEqual({(key(r), r["lost_frames"]) for r in group}, grid)
      self.assertEqual(len(group), len(grid))
      for r in group:
        n = r["lost_frames"]
        if r["kind"] == "still":
          self.assertEqual((r["start"], r["same_inputs"]), ("0.0", ""))
        else:
          ref = self.prior[key(r), "lost" if n == "" else "full"]
          self.assertEqual((r["start"], r["entry_s"]), (ref["start"], ref["entry_s"]))
          if n == "0" or (n == "" and group is self.base):
            self.assertEqual(columns(r), columns(ref))
    for a, b in zip(self.base, self.guard, strict=True):
      self.assertEqual((key(a), a["lost_frames"]), (key(b), b["lost_frames"]))
      if a["lost_frames"] == "0":
        self.assertEqual(a, b)

  def test_contacts_and_no_future_events(self):
    for row in self.base+self.guard+self.repeat+self.late:
      end = float(row["contact_s"] or 35.)
      edge = 18.+int(row["cm"])/100
      for k, val in row.items():
        if val and k.endswith("_s") and k != "entry_s":
          self.assertLessEqual(float(val), end+1e-5, (k, row))
      if row["kind"] == "still":
        self.assertFalse(row["entry_s"] or row["impact_kph"] or row["contact_s"])
      else:
        entry = float(row["start"])+(2.4 if row["kind"] == "walk" else 1.2)
        self.assertAlmostEqual(float(row["entry_s"]), entry)
        hit = bool(row["front_s"] and (not row["tail_s"] or float(row["tail_s"]) >= entry-1.e-6))
        self.assertEqual(bool(row["contact_s"]), hit)
        if hit:
          front = float(row["front_s"])
          self.assertAlmostEqual(end, max(front, entry), places=5)
          self.assertEqual(row["gap_m"], "0.0")
          self.assertEqual(row["result"], "F" if front >= entry else "L")
          self.assertEqual(row["impact_kph"], row["end_kph"])
          self.assertLessEqual(float(row["end_m"]), edge+5.23+1.e-5)
        elif row["result"] == "P":
          self.assertLess(float(row["tail_s"]), entry)
        else:
          self.assertGreater(float(row["gap_m"]), 0.)
      if row["result"] == "S":
        self.assertLessEqual(float(row["end_m"]), edge+5.23)
        self.assertEqual(float(row["end_kph"]), 0.)

  def test_recovery_and_receipt(self):
    for group in (self.base, self.guard):
      for r in group:
        fault = 15.+int(r["delay"])/10.
        n = r["lost_frames"]
        end = float(r["contact_s"] or 35.)
        back = fault+int(n)/10. if n and n != "0" else 36.
        if r["change_s"]:
          self.assertIs(group, self.guard)
          self.assertNotEqual(n, "0")
          self.assertLessEqual(fault, float(r["change_s"]))
          self.assertLessEqual(float(r["change_s"]), back+1.e-8)
        if back <= end+1.e-8:
          self.assertAlmostEqual(float(r["back_s"]), back)
          self.assertTrue(r["back_room_m"])
          if r["patch_s"]:
            self.assertGreaterEqual(float(r["patch_s"]), back-1.e-8)
        else:
          self.assertFalse(r["back_s"] or r["back_room_m"] or r["patch_s"])
        if r["motion_s"] and n != "0":
          self.assertGreaterEqual(float(r["motion_s"]), back+.1-1.e-8)

  def test_repeated_loss(self):
    rows = {(key(r), r["fault"], r["mode"]): r for r in self.repeat}
    frozen = {((*pair, cm, k), "stale", "guard") for pair, cm, k in product(GROUPS, CM, (*WALK, "still"))}
    flicker = {((*pair, "240", k), f, mode) for pair, k, f, mode in product(GROUPS, (*WALK, "still"), ("single", "double"), ("base", "guard"))}
    self.assertEqual(set(rows), frozen | flicker)
    self.assertEqual(len(self.repeat), len(rows))
    for (k, name, mode), r in rows.items():
      if k[3] != "still":
        self.assertEqual(r["start"], self.prior[k, "lost"]["start"])
      ticks = int((float(r["contact_s"] or 35.)+1.e-7)*20)+1
      after = max(0, ticks-2*(150+int(k[1])))
      active = {"stale": 0, "single": after, "double": 4*(after//6)+min(4, after % 6)}[name]
      self.assertEqual(int(r["gated"]), active)
      self.assertLessEqual(int(r["modified"]), active)
      if mode == "base" or name == "stale":
        self.assertEqual((r["modified"], r["change_s"]), ("0", ""))

  def test_plot(self):
    self.assertEqual((ROOT/"crossing_restore.svg").read_text(), view.plot(self.base, self.guard))

  def test_request_and_speed_clock(self):
    entries = read("crossing_restore_response")
    base = {(key(r), r["lost_frames"]): r for r in self.base if r["lost_frames"] != "0"}
    guard = {(key(r), r["lost_frames"]): r for r in self.guard if r["lost_frames"] != "0"}
    self.assertEqual(Counter((key(r), r["lost_frames"]) for r in entries), Counter(base.keys()))
    for r in entries:
      k = key(r), r["lost_frames"]
      a, b = base[k], guard[k]
      self.assertEqual((r["base"], r["guard"]), (a["result"], b["result"]))
      end = min(float(a["contact_s"] or 35.), float(b["contact_s"] or 35.))
      self.assertAlmostEqual(float(r["cut_s"]), end)
      fault = 15.+int(r["delay"])/10.
      self.assertAlmostEqual(float(r["fault_s"]), fault)
      self.assertLessEqual(int(r["positive"]), int(r["new"]))
      self.assertGreaterEqual(float(r["peak_gain_kph"]), 0.)
      if r["negative_s"]:
        self.assertLess(int(r["positive"]), int(r["new"]))
        self.assertLessEqual(fault, float(r["negative_s"]))
        self.assertLessEqual(float(r["negative_s"]), end)
        if r["lost_frames"]:
          self.assertLess(float(r["negative_s"]), fault+(int(r["lost_frames"])+1)/10.)
      for label in ("new_target_s", "new_pcm_s", "new_speed_s"):
        if r[label]:
          self.assertLessEqual(float(b["change_s"]), float(r[label]))
          self.assertLessEqual(float(r[label]), end)
      if r["new_speed_s"]:
        self.assertLess(float(r["new_pcm_s"]), float(r["new_speed_s"]))
      if r["new_pcm_s"]:
        self.assertLessEqual(float(r["new_target_s"]), float(r["new_pcm_s"]))

  def test_failure_when_an_old_projection_is_marked_as_fresh(self):
    stale = [r for r in self.repeat if r["fault"] == "stale"]
    self.assertEqual(Counter(r["result"] for r in stale), {"F": 8, "P": 12, "L": 2, "S": 14})
    for r in stale:
      self.assertFalse(r["motion_s"])
      if key(r)[:3] == ("slow", "5", "900"):
        self.assertEqual((r["last_patch_m"], r["last_radius_m"]), ("", ""))
        if r["kind"] in WALK:
          self.assertEqual((r["result"], r["same_inputs"], r["impact_kph"]), ("L", "1", "25.37646"))
      else:
        self.assertAlmostEqual(float(r["last_patch_m"]), 18.+int(r["cm"])/100.)
        self.assertEqual(r["last_radius_m"], "4.5")
    resumed = [r for r in stale if r["go2_s"]]
    self.assertEqual({key(r) for r in resumed}, {(p, "5", "240", "walk") for p in ("nominal", "slow")})
    for r in resumed:
      self.assertLess(float(r["stop2_s"]), float(r["go2_s"]))
      self.assertLess(float(r["go2_s"]), float(r["contact_s"]))

  def test_alternating_reports(self):
    for fault, mode in product(("single", "double"), ("base", "guard")):
      rows = [r for r in self.repeat if r["fault"] == fault and r["mode"] == mode]
      for r in rows:
        if r["kind"] == "still":
          self.assertEqual(r["result"], "S" if mode == "guard" else "P")
        else:
          self.assertEqual(bool(r["motion_s"]), fault == "double")
          self.assertEqual(r["result"], "F" if fault == "single" and mode == "base" else "S")

  def test_loss_sweep(self):
    expected = (0, 0, 14, 22, 24, 24, 24, 24)
    for n, hits in zip(view.LENGTHS, expected, strict=True):
      rows = [r for r in self.base if r["lost_frames"] == n and r["kind"] in WALK]
      collisions = [r for r in rows if r["contact_s"]]
      self.assertEqual(len(collisions), hits)
      if n in ("10", "15"):
        self.assertTrue(all(float(r["back_room_m"]) > 0. and r["use_s"] for r in collisions))
      if n == "30":
        self.assertEqual(sum(bool(r["back_s"]) for r in collisions), 12)
        self.assertEqual(sum(bool(r["use_s"]) for r in collisions), 1)

  def test_late_challenges_use_the_first_affected_exposure(self):
    cases = {(key(r), r["mode"]): r for r in self.late}
    expected = {((*p, cm, kind), mode) for p, cm, kind, mode in product(GROUPS, CM, ("still", *WALK), ("full", "base", "guard"))}
    self.assertEqual(set(cases), expected)
    self.assertEqual(len(self.late), len(expected))
    ref = {key(r): r for r in read("crossing_passage_close") if r["mode"] == "combined" and r["group"] == "later"}
    for (k, mode), r in cases.items():
      base = cases[k, "full"]
      self.assertEqual(base["receipt_room_m"], r["receipt_room_m"])
      walk = ref[(*k[:3], "walk")]
      cut = float(walk["start"])+.1
      receipt = cut+int(r["delay"])/10.
      self.assertAlmostEqual(float(r["scheduled_s"]), cut)
      self.assertAlmostEqual(float(r["receipt_s"]), receipt)
      if k[-1] != "still":
        self.assertAlmostEqual(float(r["start"])+.1, cut)
        self.assertEqual(columns(base), columns(ref[k]))
      if mode == "guard":
        self.assertAlmostEqual(float(r["change_s"]), receipt)
      else:
        self.assertFalse(r["change_s"])
      if mode != "full" and r["motion_s"]:
        self.assertGreaterEqual(float(r["motion_s"]), receipt+1.1-1e-8)

  def test_lower_impact_speed_still_counts_as_contact(self):
    groups = {(key(r), r["mode"]): r for r in self.late}
    for (k, mode), row in groups.items():
      if mode != "guard":
        continue
      ref = groups[k, "base"]
      full = groups[k, "full"]
      if k[-1] == "still":
        self.assertFalse(ref["stop2_s"] or full["stop2_s"])
        self.assertEqual(row["result"], "P")
        self.assertGreater(float(row["go2_s"]), float(row["stop2_s"]))
      else:
        self.assertTrue(all(r["result"] == "L" for r in (ref, full, row)))
        self.assertLess(float(row["impact_kph"]), min(float(r["impact_kph"]) for r in (ref, full)))
        if k[-1] == "walk":
          self.assertEqual(float(row["impact_kph"]), 0.)
          self.assertLess(float(row["stop2_s"]), float(row["contact_s"]))
          self.assertGreater(float(row["end_m"]), 18.+int(row["cm"])/100.)

  def test_early_degradation_keeps_the_cost_visible(self):
    expected = (0, 0, 4, 8, 9, 10, 12, 12)
    for n, extra in zip(view.LENGTHS, expected, strict=True):
      rows = [r for r in self.guard if r["lost_frames"] == n]
      people = [r for r in rows if r["kind"] != "still"]
      still = [r for r in rows if r["kind"] == "still"]
      self.assertTrue(all(r["result"] == "S" and not r["front_s"] for r in people))
      self.assertEqual(sum(bool(r["stop2_s"]) for r in still), extra)
      self.assertTrue(all(r["result"] == ("P" if n else "S") for r in still))
      if not n:
        self.assertFalse(any(r["motion_s"] for r in people))
        self.assertEqual(sum(bool(r["use_s"]) for r in people), 8)
    self.assertFalse(any(r["stop2_s"] for r in self.base if r["kind"] == "still"))

  def test_no_assumption_of_immediate_braking(self):
    rows = read("crossing_restore_response")
    self.assertEqual(Counter(int(r["positive"]) for r in rows), {0: 168, 2: 63, 15: 21})
    for row in rows:
      receipt = float(row["fault_s"])
      self.assertEqual(float(row["new_target_s"]), receipt)
      self.assertAlmostEqual(float(row["new_pcm_s"])-receipt, .01)
      self.assertAlmostEqual(float(row["new_speed_s"])-receipt, .07 if row["plant"] == "nominal" else .17)
      self.assertAlmostEqual(float(row["negative_s"])-receipt, {"0": .01, "2": .07, "15": .46}[row["positive"]])
    self.assertAlmostEqual(max(float(r["peak_gain_kph"]) for r in rows), 3.73847)
