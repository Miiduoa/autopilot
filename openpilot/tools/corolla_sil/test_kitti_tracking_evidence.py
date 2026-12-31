"""Check published KITTI tracking, occupancy and GPS/IMU diagnostics using only CSVs."""
import csv
from itertools import product
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[3] / "docs" / "altis" / "research"
KEY = ("seq", "source", "method")
GRID = set(product(("16", "17"), ("square", "faster"), ("greedy", "bridge", "guarded")))
DEPTHS = ("lt10", "10to20", "20to40", "ge40")
VISIBILITY = ("clear", "occluded", "unknown")
# Frames, annotated boxes and distinct people, then occupied frames, person-frames, people and bottom touches in the band.
EXPECTED = {"16": (209, 2027, 19, 100, 225, 10, 0), "17": (145, 782, 9, 125, 299, 9, 54)}


def read(name, fields):
  with (ROOT / f"{name}.csv").open(encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f))
  keyed = {tuple(r[k] for k in fields): r for r in rows}
  if not rows or len(rows) != len(keyed) or any(None in r or None in r.values() for r in rows):
    raise ValueError(f"Missing or duplicate records in {name}")
  return keyed


class TestKittiTrackingEvidence(unittest.TestCase):
  def grid(self, name):
    rows = read(name, KEY)
    self.assertEqual(set(rows), GRID)
    counts = {key: {k: int(v) for k, v in row.items() if k not in KEY} for key, row in rows.items()}
    for key, row in counts.items():
      self.assertGreaterEqual(min(row.values()), 0, key)
    return counts

  def test_stationary_sequences(self):
    rows = read("kitti_stationary", ("sequence",))
    self.assertEqual(set(rows), {("0016",), ("0017",)})
    for (sequence,), r in rows.items():
      self.assertEqual(int(r["frames"]), EXPECTED[str(int(sequence))][0])
      self.assertEqual(r["archive_sha256"], "0b93e47a01d9479b7aeffcad50c0a08566f723119b6dfb7a11da3466acaf02de")
      self.assertGreaterEqual(int(r["min_satellites"]), 4)
      for field, limit in (("max_speed_mps", .05), ("max_displacement_m", .10), ("max_yaw_delta_deg", .5),
                           ("max_posacc_m", .05), ("max_velacc_mps", .03)):
        self.assertTrue(0 < float(r[field]) <= limit, (sequence, field))

  def test_detections_and_partitions(self):
    tracks = self.grid("kitti_tracks")
    fields = ("scope", "source", "threshold", "seq")
    counts = read("range_counts", fields) | read("faster/range_counts", fields)
    windows = read("range_windows", ("trace",)) | read("faster/range_windows", ("trace",))
    for (seq, source, method), r in tracks.items():
      high = counts["sample", source, "0.5", seq]
      low = counts["sample", source, "0.25", seq]
      self.assertEqual((r["frames"], r["labels"], r["targets"]), EXPECTED[seq][:3])
      self.assertEqual(r["hits"] + r["misses"], r["labels"])
      self.assertEqual(r["hits"] + r["unmatched"], r["outputs"])
      # All high-confidence detections are emitted and scored before any low-score matches.
      for k in ("hits", "outputs"):
        self.assertEqual(r[k] - r["low_" + k], int(high[k]))
      self.assertTrue(r["low_hits"] <= r["low_outputs"] and r["outputs"] <= int(low["outputs"]))
      if method == "greedy":
        for k in ("frames", "labels", "outputs", "hits", "misses", "unmatched"):
          self.assertEqual(r[k], int(high[k]))
        sample = [w for (name,), w in windows.items() if name.startswith(f"00{seq}-") and name.endswith(f"-{source}")]
        self.assertEqual(len(sample), 13 if seq == "16" else 4)
        self.assertLessEqual(sum(int(w["hits"]) for w in sample), r["hits"])
        self.assertLessEqual(max(int(w["longest_miss"]) for w in sample), r["longest_miss"])
      for group in (*DEPTHS, *VISIBILITY, "truncated"):
        self.assertEqual(r[group + "_labels"], tracks[seq, "square", "greedy"][group + "_labels"])
        self.assertLessEqual(r[group + "_hits"], r[group + "_labels"])
      for k in ("labels", "hits"):
        self.assertEqual(sum(r[f"{g}_{k}"] for g in DEPTHS), r[k])
        # Truncation overlaps some occlusion categories.
        disjoint = sum(r[f"{g}_{k}"] for g in VISIBILITY)
        self.assertTrue(disjoint <= r[k] <= disjoint + r[f"truncated_{k}"])

  def test_identity_histories(self):
    for r in self.grid("kitti_tracks").values():
      seen = r["targets"] - r["never_seen"]
      matched = r["tracks"] - r["never_matched_tracks"]
      self.assertTrue(r["stable_ge10"] <= r["stable_ge5"] <= seen <= r["hits"])
      self.assertTrue(0 <= matched <= r["tracks"] <= r["outputs"])
      self.assertLessEqual(r["handoffs"], r["hits"] - matched)
      self.assertTrue(r["adjacent_switches"] <= r["switches"] <= r["adjacent_switches"] + r["fragmentations"])
      self.assertTrue(r["fragmentations_ge5"] <= r["fragmentations"] <= r["hits"] - seen)
      self.assertTrue(r["longest_internal_gap"] <= r["longest_miss"] <= min(r["frames"], r["misses"]))
      self.assertLessEqual(r["never_seen_max_frames"], r["longest_miss"])
      self.assertLessEqual(r["never_matched_max_run"], r["never_matched_tracks_max_frames"])
      self.assertLessEqual(r["never_matched_run_ge5"], r["never_matched_tracks_5to9"] + r["never_matched_tracks_ge10"])
      for name, bound in (("never_seen", "misses"), ("never_matched_tracks", "unmatched")):
        one, short, medium, long = (r[f"{name}_{b}"] for b in ("1", "2to4", "5to9", "ge10"))
        self.assertEqual(one + short + medium + long, r[name])
        total, peak = r[name + "_frames"], r[name + "_max_frames"]
        self.assertTrue(peak <= r["frames"] and peak <= total <= r[bound])
        self.assertTrue(one + 2 * short + 5 * medium + 10 * long <= total <= one + 4 * short + 9 * medium + peak * long)

  def test_occupancy_denominators_and_delay(self):
    tracks = self.grid("kitti_tracks")
    for key, r in self.grid("kitti_occupancy").items():
      ref = tracks[key]
      self.assertEqual(r["frames"], ref["frames"])
      self.assertEqual(tuple(r[k] for k in ("occupied_frames", "person_frames", "people", "bottom_person_frames")), EXPECTED[key[0]][3:])
      self.assertEqual((r["latency_ms"], r["lag_frames"]), (150, 2))
      self.assertLessEqual(r["covered_person_frames"], ref["hits"])
      self.assertLessEqual(r["covered_people"], ref["targets"] - ref["never_seen"])
      self.assertLessEqual(r["correct_frames"] + r["no_source_match_frames"], r["warning_frames"])
      for prefix in ("", "delayed_"):
        part = {k.removeprefix(prefix): v for k, v in r.items() if k.startswith(prefix)}
        warned, extra = part["warned_occupied_frames"], part["extra_frames"]
        self.assertEqual(part["warning_frames"], warned + extra)
        self.assertEqual(r["occupied_frames"], warned + part["missed_frames"])
        self.assertEqual(warned, part["correct_frames"] + part["wrong_only_frames"])
        self.assertTrue(part["all_covered_frames"] <= part["correct_frames"] <= part["covered_person_frames"] <= r["person_frames"])
        self.assertLessEqual(r["occupied_frames"] - part["all_covered_frames"], r["person_frames"] - part["covered_person_frames"])
        self.assertLessEqual(part["covered_people"], min(part["covered_person_frames"], r["people"]))
        self.assertLessEqual(part["bottom_covered"], min(part["covered_person_frames"], r["bottom_person_frames"]))
        self.assertTrue(max(part["extra_cyclist"], part["extra_other"]) <= part["extra_any_typed"] <= extra <= r["frames"] - r["occupied_frames"])
        self.assertLessEqual(part["extra_any_typed"], part["extra_cyclist"] + part["extra_other"])
        self.assertLessEqual(part["no_source_match_frames"], min(part["warning_frames"], ref["unmatched"]))
      # A delay shifts intact warning frames, dropping at most the final two captures.
      lost = r["warning_frames"] - r["delayed_warning_frames"]
      self.assertTrue(0 <= r["no_source_match_frames"] - r["delayed_no_source_match_frames"] <= lost <= r["lag_frames"])
      self.assertLessEqual(r["delayed_warning_frames"], r["frames"] - r["lag_frames"])
      same, source = r["delayed_same_box_id_person_frames"], r["delayed_source_id_person_frames"]
      self.assertTrue(same <= source <= min(r["person_frames"], ref["hits"]))
      self.assertLessEqual(same, r["delayed_covered_person_frames"])
