"""Cropped-image exposure counts and desk replay checks, including persistent misses."""
import csv
from itertools import product
from pathlib import Path
import unittest

from openpilot.tools.corolla_sil.light_color import COLORS, METHODS, VIEWS, summary
from openpilot.tools.corolla_sil.light_data import DATA_SHA, EXPECTED
from openpilot.tools.corolla_sil.light_replay import OBSERVATIONS, PHASES, PLANTS, POLICIES, case, weight
from openpilot.tools.corolla_sil.signals import evaluate

ROOT = Path(__file__).resolve().parents[3] / "docs" / "altis" / "research"


def read(name):
  with (ROOT / f"light_{name}.csv").open("r", newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
  if not rows or any(None in r or None in r.values() for r in rows):
    raise ValueError("Expected a complete report")
  return rows


def encoded(rows):
  return [{k: str(v) for k, v in r.items()} for r in rows]


class TestLightReplay(unittest.TestCase):
  def test_time_of_observation_and_true_change_are_distinct(self):
    missed = case("red", "unknown")
    self.assertEqual(missed.green_at, 10.)
    self.assertEqual(missed.sample(10.1), "unknown")
    self.assertEqual(missed.sample(10.2), "green")
    phantom = case("green", "red")
    self.assertEqual(phantom.green_at, 0.)
    self.assertEqual(phantom.sample(.15), "unknown")
    self.assertEqual(phantom.sample(.2), "red")
    self.assertEqual(phantom.sample(15.), "red")
    with self.assertRaises(ValueError):
      case("yellow", "red")
    with self.assertRaises(ValueError):
      evaluate(missed, "nominal", False, initial_red=True)

  def test_archive_and_splits(self):
    rows = read("data")
    self.assertEqual(len(rows), 6)
    self.assertEqual({(r["split"], r["label"]): int(r["images"]) for r in rows}, EXPECTED)
    for r in rows:
      self.assertEqual(r["archive_sha256"], DATA_SHA)
      for field in ("min_width", "min_height", "distinct_sizes"):
        self.assertGreater(int(r[field]), 0)
      for k, v in r.items():
        if k.startswith(("jpeg_", "rgb_")):
          self.assertEqual(v, "0")

  def test_independent_crop_counts_and_recalculated_confusion(self):
    rows = read("predictions")
    self.assertEqual(len(rows), 297 * len(VIEWS))
    observations = {(r["key"], r["view"]) for r in rows}
    keys = {r["key"] for r in rows}
    self.assertEqual(len(keys), 297)
    self.assertEqual(observations, set(product(keys, VIEWS)))
    truths = {}
    for r in rows:
      self.assertEqual(truths.setdefault(r["key"], r["truth"]), r["truth"])
      self.assertIn(r["neighbors"], COLORS)
      self.assertTrue(2 <= int(r["votes"]) <= 5)
      self.assertEqual(r["agree"], r["neighbors"] if r["neighbors"] == r["chroma"] and int(r["votes"]) >= 4 else "unknown")
      if r["view"] == "gray":
        self.assertEqual(r["chroma"], "unknown")
    for light in COLORS:
      self.assertEqual(list(truths.values()).count(light), EXPECTED["test", light])
    self.assertEqual(encoded(summary(rows)), read("confusion"))

  def test_replay_matrix_and_weighting(self):
    rows = read("sil")
    self.assertEqual(len(rows), 24)
    self.assertEqual({(r["truth"], r["observed"], r["plant"], r["policy"]) for r in rows},
                     set(product(PHASES, OBSERVATIONS, PLANTS, POLICIES)))
    for r in rows:
      self.assertEqual(r["memory"], "True")
      self.assertEqual(bool(r["crossing_s"]), bool(r["crossing_speed_kph"]))
      red = r["truth"] == "red" and bool(r["crossing_s"]) and float(r["crossing_s"]) < 10.
      self.assertEqual(r["red_entry"], str(red))
      self.assertEqual(r["crossed_on_green"], str(bool(r["crossing_s"]) and not red))
      r.update(red_entry=red, crossed_on_green=bool(r["crossing_s"]) and not red,
               crossing_s=r["crossing_s"] or None, min_before_line_kph=float(r["min_before_line_kph"]))
    counts = read("confusion")
    weighted = weight(counts, rows)
    self.assertEqual(encoded(weighted), read("weighted"))
    self.assertEqual(len(weighted), len(VIEWS) * len(METHODS) * 2 * 2 * 2)
    for row in weighted:
      self.assertEqual(row["red_entry"] + row["crossed_green"] + row["no_crossing"], row["n"])
      self.assertEqual(row["n"], EXPECTED["test", row["truth"]])
    for bad in (counts[:-1], counts + [counts[0]], [{**counts[0], "red": "-1"}, *counts[1:]]):
      with self.assertRaises(ValueError):
        weight(bad, rows)

  def test_guard_does_not_solve_persistent_false_green(self):
    for plant in PLANTS:
      rows = {r["observed"]: r for r in read("sil") if r["truth"] == "red" and r["policy"] == "confirm" and r["plant"] == plant}
      self.assertEqual(rows["green"]["red_entry"], "True")
      self.assertEqual(rows["unknown"]["red_entry"], "False")
      blind = next(r for r in read("sil") if r["truth"] == "red" and r["observed"] == "unknown"
                   and r["plant"] == plant and r["policy"] == "remember")
      self.assertEqual(blind["red_entry"], "True")
