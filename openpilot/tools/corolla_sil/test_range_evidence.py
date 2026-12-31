"""Cross-check published KITTI diagnostics and their paired SIL transfers, using only CSVs."""
import csv
from itertools import product
import math
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[3] / "docs" / "altis" / "research"
MODELS = ("fixed", "fitted", "ground", "blend")
DEPTHS = ("lt10", "10to20", "20to40", "ge40")
GROUPS = ("all", *DEPTHS, "clear", "truncated", "occluded", "unknown")
SAMPLE = {"13": (32, 100), "16": (209, 2027), "17": (145, 782), "18": (32, 0), "19": (32, 196)}
SEQS = {"sample": set(SAMPLE), "complete": set(SAMPLE), "development": set(map(str, range(21))) - set(SAMPLE)}
COHORT = {"0016": (12, 13, 15, 16, *range(19, 28)), "0017": (5, 6, 7, 8)}
PEOPLE = {f"{seq}-{pid:02d}" for seq, ids in COHORT.items() for pid in ids}
DETECTORS = ("full", "small", "square", "faster")
PLANTS = ("nominal", "slow")
SCENES = ("walker", "curb")
CONTROLS = set(product(("",), ("ideal", "miss"), SCENES, PLANTS)) | {("", "empty", "empty", p) for p in PLANTS}
BASE = ("scope", "source", "threshold")
RUNS = {(scope, "annotation", "0.0") for scope in SEQS} | set(product(SEQS, ("regionlets",), ("1.0", "2.0")))
RUNS.update(product(("sample",), DETECTORS, ("0.5", "0.25")))


def read(directory, name, fields):
  with (directory / f"range_{name}.csv").open(encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f))
  keyed = {tuple(row[k] for k in fields): row for row in rows}
  if not rows or len(rows) != len(keyed) or any(None in r or None in r.values() for r in rows):
    raise ValueError(f"Empty, duplicate, or incomplete records in {directory}/{name}")
  return keyed


def combined(name, fields):
  base = read(ROOT, name, fields)
  extra = read(ROOT / "faster", name, fields)
  for rows, faster in ((base, False), (extra, True)):
    if any((r.get("source") == "faster" or r.get("trace", "").endswith("-faster")) != faster for r in rows.values()):
      raise ValueError(f"Unexpected source in {name}")
  return base | extra


class TestRangeEvidence(unittest.TestCase):
  def test_cohorts_and_detection_denominators(self):
    counts = combined("counts", (*BASE, "seq"))
    self.assertEqual(set(counts), {(*run, seq) for run in RUNS for seq in SEQS[run[0]]})
    for scope, expected in (("sample", (450, 3105)), ("complete", (2092, 9826)), ("development", (5916, 1644))):
      reference = [counts[scope, "annotation", "0.0", seq] for seq in SEQS[scope]]
      self.assertEqual(tuple(sum(int(r[k]) for r in reference) for k in ("frames", "labels")), expected)
    for (scope, source, threshold, seq), r in counts.items():
      ref = counts[scope, "annotation", "0.0", seq]
      for k in ("frames", "labels", "empty_frames"):
        self.assertEqual(r[k], ref[k])
      if scope == "sample":
        self.assertEqual((int(r["frames"]), int(r["labels"])), SAMPLE[seq])
      hits, misses, unmatched = (int(r[k]) for k in ("hits", "misses", "unmatched"))
      self.assertGreaterEqual(min(hits, misses, unmatched), 0)
      self.assertEqual(hits + misses, int(r["labels"]))
      self.assertEqual(hits + unmatched, int(r["outputs"]))
      self.assertTrue(0 <= int(r["empty_outputs"]) <= unmatched)
      self.assertTrue(0 <= int(r["empty_frames"]) <= int(r["frames"]))
      if source == "annotation":
        self.assertEqual(misses + unmatched, 0)
      if threshold in ("0.5", "2.0"):
        relaxed = counts[scope, source, "0.25" if threshold == "0.5" else "1.0", seq]
        for k in ("hits", "unmatched", "outputs", "empty_outputs"):
          self.assertLessEqual(int(r[k]), int(relaxed[k]))
      if scope == "sample" and source in ("annotation", "regionlets"):
        complete = counts["complete", source, threshold, seq]
        for k in ("hits", "misses", "unmatched", "empty_frames", "empty_outputs"):
          self.assertLessEqual(int(r[k]), int(complete[k]))
          if seq in ("16", "17"):
            self.assertEqual(r[k], complete[k])

  def test_error_denominators_and_depth_partitions(self):
    counts = combined("counts", (*BASE, "seq"))
    errors = combined("errors", (*BASE, "model", "group"))
    groups = {scope: (*GROUPS, "seam") if scope == "sample" else GROUPS for scope in SEQS}
    self.assertEqual(set(errors), {(*run, m, g) for run in RUNS for m in MODELS for g in groups[run[0]]})
    for run, model in product(RUNS, MODELS):
      scope = run[0]
      table = {g: errors[*run, model, g] for g in groups[scope]}
      total = table["all"]
      for k in ("labels", "hits"):
        self.assertEqual(int(total[k]), sum(int(counts[*run, seq][k]) for seq in SEQS[scope]))
      for k in ("labels", "hits", "located", "z_over_2m", "z_under_2m", "x_off_1m", "joint_1m_2m"):
        self.assertTrue(all(0 <= int(r[k]) <= int(total[k]) for r in table.values()))
        self.assertEqual(sum(int(table[g][k]) for g in DEPTHS), int(total[k]))
        # Truncation overlaps occlusion. Only clear, occluded and unknown are disjoint.
        disjoint = sum(int(table[g][k]) for g in ("clear", "occluded", "unknown"))
        self.assertTrue(disjoint <= int(total[k]) <= disjoint + int(table["truncated"][k]))
      for k in ("z_mae", "z_bias", "x_mae"):
        weighted = sum(float(table[g][k] or 0.) * int(table[g]["located"]) for g in DEPTHS)
        if int(total["located"]):
          self.assertAlmostEqual(weighted / int(total["located"]), float(total[k]), delta=.000011)
      for g, r in table.items():
        self.assertEqual(r["labels"], errors[scope, "annotation", "0.0", "fixed", g]["labels"])
        self.assertEqual(r["hits"], errors[*run, "fixed", g]["hits"])
        n = int(r["located"])
        self.assertTrue(0 <= n <= int(r["hits"]) <= int(r["labels"]))
        if model != "ground":
          self.assertEqual(n, int(r["hits"]))
        dz = int(r["z_over_2m"]) + int(r["z_under_2m"])
        dx = int(r["x_off_1m"])
        self.assertTrue(max(0, n - dx - dz) <= int(r["joint_1m_2m"]) <= n - max(dx, dz))
        for metric in ("z_mae", "z_bias", "z_abs_p95", "x_mae", "x_abs_p95"):
          self.assertEqual(bool(r[metric]), n > 0)
          if n:
            self.assertTrue(math.isfinite(float(r[metric])))
            if metric != "z_bias":
              self.assertGreaterEqual(float(r[metric]), 0.)
        if n:
          self.assertLessEqual(abs(float(r["z_bias"])), float(r["z_mae"]))
      if scope == "sample":
        self.assertEqual(table["seam"]["labels"], "8")

  def test_paired_windows(self):
    windows = combined("windows", ("trace",))
    counts = combined("counts", (*BASE, "seq"))
    self.assertEqual(len(PEOPLE), 17)
    self.assertEqual(set(windows), {(f"{p}-{mode}",) for p in PEOPLE for mode in (*DETECTORS, "blend")})
    for (name,), r in windows.items():
      hits, gap = int(r["hits"]), int(r["longest_miss"])
      self.assertTrue(0 <= hits <= 80 and gap <= 80 - hits <= gap * (hits + 1))
      for k in ("first_hit", "min_ratio", "max_ratio", "max_abs_dx"):
        self.assertEqual(bool(r[k]), bool(hits))
      if hits:
        self.assertTrue(0 <= int(r["first_hit"]) <= gap)
        self.assertTrue(0 < float(r["min_ratio"]) <= float(r["max_ratio"]) < math.inf)
        self.assertTrue(0 <= float(r["max_abs_dx"]) < math.inf)
      if name.endswith("-blend"):
        square = windows[name.removesuffix("blend") + "square",]
        for k in ("hits", "first_hit", "longest_miss"):
          self.assertEqual(r[k], square[k])
    # Count each underlying detector once. The blended geometry uses the square mask.
    for seq, mode in product(COHORT, DETECTORS):
      hits = sum(int(windows[f"{seq}-{pid:02d}-{mode}",]["hits"]) for pid in COHORT[seq])
      ref = counts["sample", mode, "0.5", str(int(seq))]
      self.assertLessEqual(hits, int(ref["hits"]))
      self.assertLessEqual(80 * len(COHORT[seq]) - hits, int(ref["misses"]))

  def test_replay_pairs_and_controls(self):
    fields = ("trace", "mode", "scene", "plant")
    base = read(ROOT, "replay", fields)
    extra = read(ROOT / "faster", "replay", fields)
    for key in CONTROLS:
      self.assertEqual(base[key], extra[key])
    for source, runs in ((ROOT, base), (ROOT / "faster", extra)):
      windows = read(source, "windows", ("trace",))
      expected = product((name for name, in windows), ("mask", "residual"), SCENES, PLANTS)
      self.assertEqual(set(runs), CONTROLS | set(expected))
      for (trace, mode, scene, plant), r in runs.items():
        with self.subTest(trace=trace, mode=mode, scene=scene, plant=plant):
          self.check_timing(r)
          if not trace:
            self.assertEqual(bool(r["contact_s"]), scene == "walker" and mode == "miss")
            if mode in ("empty", "miss"):
              self.assertEqual(r["deliveries"], "0")
            else:
              self.assertEqual(r["delivery_s"], "0.15")
            continue
          w = windows[trace,]
          hits = int(w["hits"])
          self.assertLessEqual(int(r["deliveries"]), hits)
          if r["delivery_s"]:
            self.assertGreaterEqual(round(float(r["delivery_s"]) * 1000), 150 + 100 * int(w["first_hit"]))
          self.assertEqual(r["delivery_s"], runs[trace, "mask", scene, plant]["delivery_s"])
          if mode == "mask" and trace.endswith("-blend"):
            paired = trace.removesuffix("blend") + "square"
            self.assertEqual(r, {**runs[paired, mode, scene, plant], "trace": trace})
          if not hits or (hits == 80 and mode == "mask"):
            control = runs["", "ideal" if hits else "miss", scene, plant]
            self.assertEqual(r, {**control, "trace": trace, "mode": mode})

  def test_trend_pairs(self):
    fields = ("trace", "mode", "scene", "plant")
    baseline = read(ROOT, "replay", fields) | read(ROOT / "faster", "replay", fields)
    checks = read(ROOT, "trend", fields) | read(ROOT, "both", fields)
    names = {n for n, _, _, _ in checks}
    self.assertEqual(len(names), 10)
    self.assertEqual(set(checks), set(product(names, ("trend", "both"), SCENES, PLANTS)))
    for (name, _, scene, plant), row in checks.items():
      self.check_timing(row)
      self.assertEqual(row["delivery_s"], baseline[name, "residual", scene, plant]["delivery_s"])

  def check_timing(self, r):
    self.assertEqual(float(r["horizon_s"]), 20.)
    hit = bool(r["contact_s"])
    end = float(r["contact_s"]) if hit else 19.99
    if hit:
      self.assertEqual((r["scene"], r["contact_actor"]), ("walker", "A"))
      self.assertTrue(4.75 <= end <= 6.75)
      self.assertIn(r["contact_type"], ("front", "side", "corner"))
      self.assertGreaterEqual(float(r["impact_kph"]), 0.)
    else:
      self.assertFalse(r["contact_actor"] or r["contact_type"] or r["impact_kph"])
    for k, value in r.items():
      if k.endswith("_s") and k != "horizon_s" and value:
        self.assertTrue(0. <= float(value) <= end, k)
    for k in ("terminal_stop", "cleared_zone", "hold_at_cutoff", "yield_at_cutoff"):
      self.assertIn(r[k], ("",) if hit else ("True", "False"))
    if r["yield_at_cutoff"] == "True":
      self.assertEqual(r["hold_at_cutoff"], "True")
    slots, delivered = int(r["delivery_slots"]), int(r["deliveries"])
    self.assertTrue(0 <= delivered <= slots <= 80)
    # CSV contact times are rounded to four decimals. A sample exactly on the
    # rounded boundary may fall on either side of the unrounded first contact.
    timeline = [ms / 1000 for ms in range(150, 8051, 100)]
    self.assertLessEqual(sum(t < end for t in timeline), slots)
    self.assertLessEqual(slots, sum(t <= end for t in timeline))
    self.assertEqual(bool(r["delivery_s"]), bool(delivered))
    self.assertEqual(bool(r["last_delivery_s"]), bool(delivered))
    if delivered:
      first, last = (timeline.index(float(r[k])) for k in ("delivery_s", "last_delivery_s"))
      self.assertTrue(first + delivered - 1 <= last < slots)
    for earlier, later in (("delivery_s", "hold_s"), ("hold_s", "yield_s"), ("yield_s", "changed_s"), ("stop_s", "restart_s")):
      if r[later]:
        self.assertLessEqual(float(r[earlier]), float(r[later]))
    self.assertEqual(bool(r["crossing_s"]), bool(r["crossing_kph"]))
    self.assertEqual(bool(r["stop_s"]), bool(r["first_stop_gap_m"]))
    if r["a_move_m"]:
      self.assertEqual(r["scene"], "walker")
      self.assertGreaterEqual(float(r["a_move_m"]), 0.)
    for k in ("a_move_s", "a_command_s"):
      if r[k]:
        self.assertTrue(r["a_move_m"])
        self.assertTrue(4.75 <= float(r[k]) <= 6.75)
        self.assertLess(float(r["stop_s"]), float(r[k]))


if __name__ == "__main__":
  unittest.main()
