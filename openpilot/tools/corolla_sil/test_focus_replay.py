"""Cross-check fixed-scene trajectories, contact changes, rear horizons and drift cutoffs."""
from itertools import product
import unittest

from openpilot.tools.corolla_sil import edge_replay, focus_control, focus_drift, focus_pair
from openpilot.tools.corolla_sil.test_moving_replay_evidence import PLANTS, read


def number(s):
  return float(s) if s else None


def key(r):
  return int(r["seq"]), int(r["start"]), int(r["end"]), r["plant"]


class TestComparisons(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.rows = read("focus_replay")
    cls.baseline = {r["run"]: r for r in cls.rows if r["mode"] == "prior"}

  def test_grid_and_old_square_outputs(self):
    expected = list(product(focus_control.WINDOWS, PLANTS, (.2, .3, .5), focus_pair.MODES))
    self.assertEqual([(key(r)[:3], r["plant"], float(r["delay_s"]), r["mode"]) for r in self.rows], expected)
    self.assertEqual(len(self.baseline), 72)
    old = {r["run"]: r for r in read("edge_replay") if r["source"] == "square"}
    self.assertEqual(set(old), {str(i) for i in range(72, 108)})
    for name, o in old.items():
      r = self.baseline[name]
      self.assertEqual(key(r), key(o))
      self.assertEqual(int(r["boxes"]), int(o["prior_boxes"])+int(o["added_boxes"]))
      for field in edge_replay.FIELDS:
        self.assertEqual(r[field], o[field], (name, field))

  def test_schedules_and_common_rear_horizons(self):
    lookup = {(r["run"], r["mode"]): r for r in self.rows}
    for r in self.rows:
      run = r["run"]
      base = self.baseline[run]
      self.assertEqual(key(r), key(base))
      self.assertEqual(r["boxes"], base["boxes"])
      self.assertEqual(base["added"], "0")
      self.assertFalse(base["first_s"])
      self.assertEqual(r["prior_mask"], base["mask"])
      self.assertEqual(r["gps_prior_mask"], base["gps_mask"])
      end = (int(r["end"])-int(r["start"]))/10.
      common = min(float(a["contact_s"]) if a["contact_s"] else end for a in (base, r))
      self.assertEqual(float(r["common_end_s"]), common)
      for p in ("rear_base_", "rear_"):
        if r[p+"contact_s"]:
          self.assertLessEqual(float(r[p+"contact_s"]), common)
          self.assertEqual(float(r[p+"min_gap_m"]), 0.)
      if not r["first_s"]:
        self.assertEqual(float(r["slower_kph"]), 0.)
        self.assertEqual(float(r["faster_kph"]), 0.)
        for k in edge_replay.FIELDS:
          self.assertEqual(r[k], base[k])
      if r["same_as"]:
        same = lookup[run, r["same_as"]]
        self.assertTrue(focus_pair.MODES.index(r["same_as"]) < focus_pair.MODES.index(r["mode"]))
        self.assertEqual([v for k, v in r.items() if k not in ("mode", "same_as")],
                         [v for k, v in same.items() if k not in ("mode", "same_as")])
      added = [int(lookup[run, m]["added"]) for m in ("extra", "confirmed", "late")]
      self.assertTrue(added[0] >= added[1] >= added[2] >= 0)

  def test_all_cutoffs_use_earlier_path_and_never_reopen(self):
    records = read("focus_drift")
    changes = [r for r in self.rows if r["mode"] != "prior"]
    self.assertEqual(len(records), 216)
    for r, d in zip(changes, records, strict=True):
      base = self.baseline[r["run"]]
      for k in ("run", "mode", "first_s"):
        self.assertEqual(d[k], r[k])
      end = (int(r["end"])-int(r["start"]))/10.
      self.assertEqual(float(d["end_s"]), end)
      previous = [0., 0.]
      for limit in focus_drift.LIMITS:
        p = f"m{limit}_"
        spans = [float(d[p+k+"_s"]) for k in ("base", "new")]
        self.assertTrue(all(earlier <= val <= end for earlier, val in zip(previous, spans, strict=True)))
        previous = spans
        t = float(d[p+"paired_s"])
        self.assertEqual(t, min(spans))
        active = bool(r["first_s"]) and float(r["first_s"]) <= min(t, float(r["common_end_s"]))
        self.assertEqual(d[p+"change_before_cut"], str(active))
        for src, name in ((base, "base"), (r, "new")):
          for pose in ("", "gps_"):
            hit = number(src[pose+"contact_s"])
            self.assertEqual(d[p+pose+name], focus_drift.status(hit, t, end))

  def test_diagnostic_replay_and_ambiguous_separation(self):
    original = {r["mode"]: r for r in read("focus_trace")}
    for row in [r for r in self.rows if r["run"] == "77"]:
      ref = original[row["mode"]]
      for k in ("plan_s", "pcm_s", "decel_s", "contact_id", "contact_s", "gps_contact_s", "impact_kph", "gps_impact_kph"):
        self.assertEqual(row[k], ref[k])
      self.assertEqual(row["wait_s"], ref["first_s"])
    p, e, c, lag = [r for r in self.rows if r["run"] == "78"]
    self.assertEqual((p["contact_id"], p["contact_type"]), ("5", "front"))
    for d in (e, c):
      self.assertEqual((d["contact_id"], d["contact_type"]), ("8", "side"))
    self.assertEqual((lag["gap_m"], lag["gps_nearest_id"], lag["gps_contact"]), ("0.00315", "8", "True"))
    for r in self.rows:
      for prefix in ("", "gps_"):
        hit = r[prefix+"contact"] == "True"
        self.assertEqual(bool(r[prefix+"contact_s"]), hit)
        for k, i in (("contact_mask", 12), ("mask", 3)):
          self.assertEqual(len(r[prefix+k]), 2*i+1)
          self.assertEqual(r[prefix+k][i] == "1", hit)

  def test_silent_reference_and_additional_deceleration(self):
    controls = read("focus_control")
    self.assertEqual([key(r) for r in controls], [(*window, plant) for window in focus_control.WINDOWS for plant in PLANTS])
    silent = {key(r): r for r in controls}
    selected = []
    for r in self.rows:
      ref = silent[key(r)]
      self.assertEqual(r["initial_kph"], ref["initial_kph"])
      if not int(r["boxes"])+int(r["added"]):
        for k in ("peak_decel", "contact_s", "gps_contact_s", "gap_m", "gps_gap_m", "stop_s"):
          self.assertEqual(r[k], ref[k])
      if r["run"].startswith("c") and not (ref["contact_s"] or ref["gps_contact_s"]):
        selected.append(r)
    self.assertEqual(len(selected), 33*4)
    for mode, hard, rear in zip(focus_pair.MODES, [13, 21, 21, 21], [0, 2, 2, 1], strict=True):
      group = [r for r in selected if r["mode"] == mode]
      self.assertEqual(sum(float(r["peak_decel"]) >= 2. for r in group), hard)
      self.assertEqual(sum(bool(r["rear_contact_s"]) for r in group), rear)
