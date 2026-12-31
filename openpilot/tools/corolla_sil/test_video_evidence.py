"""Check the published video diagnostics and paired SIL outcomes. Standard library only."""
import csv
from itertools import product
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[3] / "docs" / "altis" / "research"
ALL = ("02", "04", "05", "09", "10", "11", "13")
MODES = {"full": ALL, "small": ("05", "10", "13"), "public": ALL}
POLICIES = ("greedy", "bridge_high", "bridge", "loose", "guarded")
SCHEDULES = ("greedy", "bridge", "loose", "guarded")
PLANTS = ("nominal", "slow")
SCENES = ("one", "second_wave")


def read(name, keys):
  with (ROOT / f"{name}.csv").open(encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f))
  result = {tuple(row[k] for k in keys): row for row in rows}
  if len(rows) != len(result) or any(None in r or None in r.values() for r in rows):
    raise ValueError(name)
  return result


class TestVideoEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.runs = {name: read("video_" + name, ("clip", "policy")) for name in MODES}
    cls.masks = {name: read("masks_" + name, ("policy", "window", "scene", "plant")) for name in MODES}

  def test_dimensions_and_consistency(self):
    for mode, table in self.runs.items():
      self.assertEqual(set(table), set(product(("MOT17-" + key for key in MODES[mode]), POLICIES)))
      for (clip, _), row in table.items():
        self.assertEqual(row["mode"], mode)
        self.assertEqual(int(row["labels"]), int(row["matches"]) + int(row["misses"]))
        self.assertLessEqual(int(row["gaps_ge_half_sec"]), int(row["gaps"]))
        self.assertLessEqual(int(row["adjacent_changes"]), int(row["track_changes"]))
        self.assertLessEqual(int(row["never_matched"]), int(row["targets"]))
        for subset in ("zero_visibility", "low_visibility", "small", "in_frame_vis90"):
          self.assertLessEqual(int(row[subset + "_hits"]), int(row[subset]))
          self.assertLessEqual(int(row[subset + "_hits"]), int(row["matches"]))
        self.assertLessEqual(int(row["zero_visibility"]), int(row["low_visibility"]))
        self.assertLessEqual(int(row["low_visibility"]) + int(row["in_frame_vis90"]), int(row["labels"]))
        ref = self.runs["full"][clip, "greedy"]
        for k in ("labels", "targets", "frames", "fps", "small", "zero_visibility", "low_visibility", "in_frame_vis90"):
          self.assertEqual(row[k], ref[k])

  def test_fixed_dataset_and_public_box_counts(self):
    rows = [r for (name, method), r in self.runs["full"].items() if method == "greedy"]
    for k, total in (("frames", 5316), ("targets", 546), ("labels", 112297), ("zero_visibility", 10485)):
      self.assertEqual(sum(int(r[k]) for r in rows), total)
    for method, total in (("greedy", 63730), ("loose", 65121)):
      rows = [r for (_, p), r in self.runs["public"].items() if p == method]
      self.assertEqual(sum(int(r["matches"]) + int(r["unmatched_outputs"]) for r in rows), total)

  def test_high_score_ablation_and_low_score_subset(self):
    for mode, table in self.runs.items():
      for key in MODES[mode]:
        clip = "MOT17-" + key
        a, b, _, loose, _ = [table[clip, p] for p in POLICIES]
        for field in a.keys() - {"policy", "track_changes", "owner_changes", "adjacent_changes"}:
          self.assertEqual(a[field], b[field])
        for name in ("bridge", "guarded"):
          row = table[clip, name]
          for field in ("matches", "unmatched_outputs"):
            self.assertLessEqual(int(a[field]), int(row[field]))
          output = int(row["matches"]) + int(row["unmatched_outputs"])
          self.assertLessEqual(output, int(loose["matches"]) + int(loose["unmatched_outputs"]))

  def test_alignment_uses_common_detection_interval(self):
    table = read("alignment", ("clip", "label_offset_s"))
    self.assertEqual(set(table), set(product(("MOT17-" + k for k in ALL), ("-1", "0", "1"))))
    for (clip, delta), r in table.items():
      base = self.runs["full"][clip, "greedy"]
      fps, n = int(base["fps"]), int(base["frames"])
      self.assertEqual(r["mode"], "full")
      self.assertEqual(int(r["frames"]), n - 2 * fps)
      self.assertEqual(int(r["first_detection_frame"]), 1 + fps)
      self.assertEqual(int(r["last_detection_frame"]), n - fps)
      self.assertEqual(r["detections"], table[clip, "0"]["detections"])
      for end in ("first", "last"):
        self.assertEqual(int(r[end + "_label_frame"]) - int(r[end + "_detection_frame"]), fps * int(delta))
      self.assertLessEqual(int(r["matches"]), min(int(r["labels"]), int(r["detections"])))
      if delta == "0":
        self.assertLessEqual(int(r["matches"]), int(base["matches"]))

  def test_cohort_and_sampling(self):
    table = read("cohort", ("mode", "policy", "slice"))
    self.assertEqual(set(table), set(product(MODES, POLICIES, ("first_8s", "later", "short", "sampled"))))
    for mode, method in product(MODES, POLICIES):
      rows = [table[mode, method, part] for part in ("first_8s", "later", "short", "sampled")]
      self.assertEqual([int(r["labels"]) for r in rows], [2400, 962, 8280, 1920])
      for k in ("labels", "matches", "low_visibility"):
        self.assertEqual(sum(int(r[k]) for r in rows[:3]), int(self.runs[mode]["MOT17-13", method][k]))
      key = "greedy" if method == "bridge_high" else method
      total = sum(int(self.masks[mode][key, str(w), "one", "nominal"]["matched_samples"]) for w in range(1, 13))
      self.assertEqual(int(rows[-1]["matches"]), total)
      self.assertLessEqual(total, int(rows[0]["matches"]))
      self.assertEqual(int(rows[0]["below_50px"]), 1794)

  def test_short_gap_followup_preserves_baseline_and_counterexample(self):
    table = read("recovery", ("window", "scene", "plant", "method"))
    self.assertEqual(set(table), set(product(("8", "10"), ("one", "unseen_parallel"), PLANTS, ("projected", "refit"))))
    for window, plant in product(("8", "10"), PLANTS):
      ref = self.masks["public"]["greedy", window, "one", plant]
      self.assertEqual(ref["matched_samples"], "153")
      recorded = table[window, "one", plant, "projected"]
      for k in recorded:
        self.assertEqual(recorded[k], ref[k])
      self.assertEqual(recorded["terminal_stop"], str(window == "8"))
      self.assertEqual(table[window, "one", plant, "refit"]["cleared_zone"], "True")
      for method in ("projected", "refit"):
        hidden = table[window, "unseen_parallel", plant, method]
        single = table[window, "one", plant, method]
        for k in ("stop_s", "restart_s", "max_holds", "changed_s"):
          self.assertEqual(single[k], hidden[k])
        self.assertEqual(hidden["contact_actor"], "B" if single["restart_s"] else "")

  def test_transfer_cases_and_censoring(self):
    prior = read("groups", ("scene", "plant", "method"))
    single = read("yield", ("scene", "plant", "method"))
    for mode, rows in self.masks.items():
      self.assertEqual(set(rows), set(product(SCHEDULES, map(str, range(1, 13)), SCENES, PLANTS)))
      for (policy, window, case, plant), r in rows.items():
        self.assertEqual(r["mode"], mode)
        self.assertEqual(r["method"], "projected")
        self.assertEqual(r["matched_samples"], rows[policy, window, "one", "nominal"]["matched_samples"])
        self.assertTrue(0 <= int(r["matched_samples"]) <= 160)
        if r["contact_s"]:
          self.assertEqual(r["contact_actor"], "A" if case == "one" else "B")
          self.assertFalse(r["cleared_zone"] or r["terminal_stop"])
          for k, value in r.items():
            if k.endswith("_s") and value:
              self.assertLessEqual(float(value), float(r["contact_s"]))
        else:
          self.assertIn(r["terminal_stop"], ("True", "False"))
          self.assertIn(r["cleared_zone"], ("True", "False"))
        delivery = r["a_delivery_s"] if case == "one" else r["b_delivery_s"]
        if delivery:
          self.assertGreaterEqual(float(delivery), .15 if case == "one" else 6.15)
        if int(r["matched_samples"]) == 0:
          self.assertFalse(delivery)
          base = single["miss", plant, "predict"] if case == "one" else prior["miss", plant, "projected"]
          for k in ("crossing_s", "crossing_kph", "restart_s", "contact_s", "contact_type", "impact_kph"):
            self.assertEqual(r[k], base[k])


if __name__ == "__main__":
  unittest.main()
