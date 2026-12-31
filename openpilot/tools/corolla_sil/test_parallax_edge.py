"""Stereo crop geometry and paired KITTI evidence. No camera or driving stack required."""
from itertools import product
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from openpilot.tools.corolla_sil import parallax_edge as pe, parallax_edge_grid as edge, parallax_grid as pg, pixel_depth as pd
from openpilot.tools.corolla_sil.pixel_replay import Retain
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


class TestCrop(unittest.TestCase):
  def test_original_origin_and_scale(self):
    sample = pd.LEFT[14]
    image = np.arange(sample.height*sample.width, dtype=np.uint8).reshape(sample.height, sample.width)

    def resize(crop, size, interpolation):
      self.assertEqual(size, (crop.shape[1]//2, 136))
      self.assertEqual(interpolation, 1)
      return crop[::2, ::2]

    cv = SimpleNamespace(IMREAD_GRAYSCALE=0, INTER_AREA=1, imdecode=lambda _a, _b: image, resize=resize)
    prior = pd.decode(cv, b"", sample, 2)
    current = pd.decode(cv, b"", sample, 2, crop_stop=1216)
    np.testing.assert_array_equal(pd.decode(cv, b"", sample, 1), image)
    np.testing.assert_array_equal(current, image[98:370:2, 96:1216:2])
    np.testing.assert_array_equal(current[:, :480], prior)
    self.assertEqual((prior.shape, current.shape), ((136, 480), (136, 560)))
    for end in (96, 1215, 1226, 1216., True):
      with self.assertRaises(ValueError):
        pd.decode(cv, b"", sample, 2, crop_stop=end)
    with self.assertRaises(ValueError):
      pd.decode(cv, b"", sample, 1, crop_stop=1216)

  def test_box_overlap_and_both_camera_horizontal_projection(self):
    row = np.array([5, 1, 1000, 90, 1112, 106, 456, 1, 1, 0, 0], float)
    p = np.array([[1., 0., 600., 0.], [0., 1., 180., 0.], [0., 0., 1., 0.]])
    q = p.copy()
    q[0, 3] = -10.
    self.assertEqual(pe.exposure(row, (p, q)), {"old_fraction": .25, "new_fraction": .5, "old_both_x": 0, "new_both_x": 1})
    row[6] = -504.
    self.assertFalse(pe.exposure(row, (p, q))["new_both_x"])
    row[6] = 616.
    self.assertFalse(pe.exposure(row, (p, q))["new_both_x"])
    row[8] = 0.
    with self.assertRaises(ValueError):
      pe.exposure(row, (p, q))

  def test_same_delivery_shift_does_not_shorten_a_gap_at_rest(self):
    for delay in (0, 5):
      start = 2*(91+delay)
      for gap in (10, 11, 12, 13, 18):
        guard = Retain(10)
        guard.step(start-1, 2., (12.,), False)
        retained = [guard.step(start+i, 2., (), i in (0, 2*gap)) for i in range(2*gap+1)]
        self.assertTrue(all(retained[:22]))
        self.assertEqual(retained[-1], (12.,) if gap <= 11 else ())

  def test_isolated_cache(self):
    key = 12
    grid = np.zeros((2, len(pd.LEFT[key].frames), len(pg.X), len(pd.Z)), np.float32)
    grid[0, 0, 5, 6] = 2.
    with tempfile.TemporaryDirectory() as folder:
      here = Path(folder)
      edge.save(here, key, grid)
      with self.assertRaises(FileExistsError):
        edge.save(here, key, grid)
      np.testing.assert_array_equal(edge.load(here, key), grid)
      with np.load(edge.path(here, key), allow_pickle=False) as packed:
        saved = dict(packed)
      for mismatch in ({"left": pd.RIGHT[key][2]}, {"edge": 1056}, {"lags": (1, 0)}, {"grids": grid[:, :-1]}):
        np.savez_compressed(edge.path(here, key), allow_pickle=False, **(saved | mismatch))
        with self.assertRaises(ValueError):
          edge.load(here, key)


def indexed(rows, *columns):
  table = {tuple(r[k] for k in columns): r for r in rows}
  if len(rows) != len(table):
    raise ValueError("Repeated measurement")
  return table


class TestPairedEvidence(unittest.TestCase):
  def test_denominators_and_signed_deltas(self):
    paired = indexed(read("parallax_edge_summary"), "seq", "mode", "edge")
    prior = indexed(read("parallax_summary"), "seq", "mode")
    changes = indexed(read("parallax_edge_changes"), "seq")
    seqs = set(map(str, pd.LEFT))
    self.assertEqual(set(paired), set(product(seqs, ("sync", "skew"), ("1056", "1216"))))
    self.assertEqual(set(changes), {(seq,) for seq in seqs})
    for seq, mode in product(seqs, ("sync", "skew")):
      a, b = (paired[seq, mode, e] for e in ("1056", "1216"))
      self.assertEqual(a, {"edge": "1056", **prior[seq, mode]})
      self.assertEqual(int(a["frames"]), len(pd.LEFT[int(seq)].frames)-1)
      for field in ("frames", "positive", "empty", "no_ped", "people", "in", "out", "unknown"):
        self.assertEqual(a[field], b[field])
      for group in ("in", "out", "unknown"):
        self.assertTrue(0 <= int(b[group+"_hit"]) <= int(b[group+"_pair"]) <= int(b[group]))
      if mode == "sync":
        flips = changes[seq,]
        for name in ("in", "out", "unknown", "surface", "empty_surface", "empty_extra", "no_ped_extra"):
          k = name+"_hit" if name in ("in", "out", "unknown") else name
          self.assertEqual(int(b[k])-int(a[k]), int(flips[name+"_gain"])-int(flips[name+"_loss"]))

  def test_projection_denominators(self):
    paired = indexed(read("parallax_edge_summary"), "seq", "mode", "edge")
    rows = indexed(read("parallax_edge_exposure"), "seq", "label", "edge")
    self.assertEqual(len(rows), 72)
    for (key, label, stop), r in rows.items():
      ref = paired[key, "sync", stop]
      self.assertEqual(sum(int(r[k]) for k in ("none", "partial", "full")), int(r["people"]))
      self.assertEqual(r["people"], ref["people" if label == "central" else label])
      self.assertEqual(r["paired"], ref["aligned" if label == "central" else label+"_pair"])
      self.assertTrue(0 <= int(r["both_x"]) <= int(r["people"]))
      if label != "central":
        self.assertEqual(r["forecast"], ref[label+"_hit"])
      if stop == "1216":
        old = rows[key, label, "1056"]
        self.assertGreaterEqual(int(r["both_x"]), int(old["both_x"]))
        self.assertGreaterEqual(int(r["full"]), int(old["full"]))
        self.assertLessEqual(int(r["none"]), int(old["none"]))
    for reference in read("parallax_crop"):
      if reference["seq"] == "all":
        self.assertEqual(sum(int(r[reference["view"]]) for (_, group, stop), r in rows.items()
                             if stop == "1056" and group == "in"), int(reference["samples"]))

  def test_pair_by_frame_and_person(self):
    rows = read("parallax_edge_incoming")
    keys = ("seq", "frame", "id")
    people = indexed([r for r in rows if r["label"] == "in"], *keys)
    prior = indexed(read("parallax_incoming"), *keys)
    self.assertEqual(set(people), set(prior))
    self.assertEqual(len(people), 714)
    self.assertEqual(len({(seq, pid) for seq, _, pid in people}), 45)
    for k, r in people.items():
      self.assertEqual((r["old_pair"], r["old_hit"]), (prior[k]["paired"], prior[k]["predicted"]))
    for r in rows:
      self.assertTrue(0 <= float(r["old_fraction"]) <= float(r["new_fraction"]) <= 1)
      self.assertLessEqual(r["old_both_x"], r["new_both_x"])
      for side in ("old", "new"):
        self.assertTrue(0 <= int(r[side+"_hit"]) <= int(r[side+"_pair"]) <= 1)
      if r["label"] != "in":
        self.assertNotEqual(r["old_hit"], r["new_hit"])
    for flips in read("parallax_edge_changes"):
      for name, side in product(("in", "out", "unknown"), ("gain", "loss")):
        total = sum(r["label"] == name and r["seq"] == flips["seq"] and
                    int(r["new_hit"])-int(r["old_hit"]) == (1 if side == "gain" else -1) for r in rows)
        self.assertEqual(total, int(flips[f"{name}_{side}"]))

  def test_replay_prefix_and_timeline(self):
    keys = ("run", "fault", "mode")
    prior = indexed(read("parallax_replay"), *keys)
    results = indexed(read("parallax_edge_replay"), "edge", *keys)
    self.assertEqual(set(results), set(product(("1056", "1216"), ("107",), ("unmarked", "clear"), ("one", "wide", "long"))))
    for (stop, *k), r in results.items():
      if stop == "1056":
        self.assertEqual({key: r[key] for key in prior[tuple(k)]}, prior[tuple(k)])
      self.assertFalse(r["prior_changed_s"] or r["changed_s"])
      self.assertEqual(r["until_s"], r["prior_shared_s"])
      self.assertEqual(r["gps_contact_s"], "")
      if r["fault"] == "unmarked":
        self.assertEqual((r["launch_s"], r["until_s"], r["last_hold_s"]), ("11.93", "14.79762", "10.65"))
        self.assertEqual((r["contact_type"], r["contact_ids"], r["impact_kph"]), ("front", "83", "13.65257"))
      else:
        self.assertEqual((r["launch_s"], r["until_s"], r["last_hold_s"]), ("9.71", "15.8", "8.45"))
        self.assertEqual(r["contact_s"], "")
      self.assertEqual(r["delay_s"], "0.5")
      self.assertEqual(r["stop_s"], "2.93")
      self.assertLessEqual(float(r["last_hold_s"]), float(r["until_s"]))
    rows = read("parallax_edge_timeline")
    for stop in ("1056", "1216"):
      summary = results[stop, "107", "unmarked", "long"]
      ts = [r for r in rows if r["edge"] == stop]
      if stop == "1056":
        for r, old in zip(ts, read("parallax_timeline"), strict=True):
          self.assertEqual({key: r[key] for key in old}, old)
      for pos, r in enumerate(ts):
        self.assertEqual(int(r["frame"]), pos+925)
        self.assertEqual(float(r["received_s"]), (pos+30)/10.)
        self.assertLessEqual(float(r["received_s"]), float(summary["until_s"]))
        if r["tracks3"]:
          self.assertEqual(r["alert"], "1")
      self.assertEqual(sum(int(r["alert"]) for r in ts), int(summary["positive"]))
      current = {int(r["frame"]): r for r in ts}
      self.assertEqual([f for f in range(992, 1016) if current[f]["alert"] == "1"],
                       ([] if stop == "1056" else [1004, 1006, 1007]) + list(range(1009, 1016)))
      self.assertEqual((current[1001]["retained"], current[1002]["retained"], current[1004]["retained"]), ("1", "0", "0"))
      self.assertEqual(current[1032]["people3"], "-")
      if stop == "1216":
        for f in range(1000, 1016):
          hit = abs(float(current[f]["x83"]))-1.2 <= 3*abs(float(current[f]["vx83"]))
          self.assertEqual(hit, current[f]["people3"] == "83")
      first = (next(int(r["frame"]) for r in ts if float(r["fraction"] or 0) > 0.),
               next(int(r["frame"]) for r in ts if r["id83"]),
               next(int(r["frame"]) for r in ts if "83" in r["people3"].split("|")))
      self.assertEqual(first, (1004, 1006, 1009) if stop == "1056" else (992, 997, 1004))


if __name__ == "__main__":
  unittest.main()
