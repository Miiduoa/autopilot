"""Synthetic geometry, chronology and regression checks on the desktop station audit."""
from collections import Counter
import unittest

import numpy as np

from openpilot.tools.corolla_sil import parallax_grid as pg, parallax_station as ps, parallax_station_score as score
from openpilot.tools.corolla_sil import parallax_station_truth as gt, pixel_depth as pd, view_camera
from openpilot.tools.corolla_sil import parallax_station_broad as broad
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


def blank(n):
  return np.zeros((n, len(pg.X), len(pd.Z)), dtype=np.float32), np.repeat(np.eye(4)[None], n, axis=0)


def stamp(data, t, x, z):
  data[t, pg.RADIUS+round(10*x), round((z-3.)*4)] = .05


def person(pid, x, z):
  return gt.Person(pid, np.array([x, 1.7, z]), z-1.8, 0)


def truth(p):
  return gt.Truth(p, int(bool(p)), None, None, False, False)


class TestStation(unittest.TestCase):
  def test_delivery_and_hold_expiry(self):
    grid, poses = blank(14)
    stamp(grid, 0, 0., 6.)
    stamp(grid, 2, 1.2, 9.)
    shots = list(ps.stream(grid, poses, poses))
    for d in ps.DELAYS:
      for t, row in enumerate(shots, 1):
        for method in ps.METHODS:
          c = row[d][method]
          duration = ps.KEEP if method in ("minimum", "fallback") else 0
          self.assertEqual(c is not None, 2+d <= t <= 2+d+duration)
          if c:
            self.assertEqual((c.source, c.x), (2, 1.2))
            self.assertAlmostEqual(c.distance, 7.2 if method in ("peak", "cell") else 7.)

  def test_motion_and_prefix(self):
    grid, poses = blank(10)
    stamp(grid, 1, 1.4, 11.)
    stamp(grid, 1, 0., 14.)
    poses[3, :3, 3] = [.4, 0., 1.]
    shots = list(ps.stream(grid, poses, poses))
    r = shots[2][2]
    self.assertAlmostEqual(r["face"].distance, 8.)
    self.assertAlmostEqual(r["raw"].distance, 12.)
    self.assertAlmostEqual(r["cell"].distance, 8.2)
    grid[2:] = 0.
    stamp(grid, 2, 0., 3.)
    poses[4:, 2, 3] = 11.
    self.assertEqual(r, list(ps.stream(grid, poses, poses))[2][2])

  def test_disappeared_and_handoff(self):
    grid, poses = blank(12)
    stamp(grid, 1, 0., 6.)
    stamp(grid, 2, 0., 13.)
    stamp(grid, 4, 0., 5.)
    stream = list(ps.stream(grid, poses, poses))
    self.assertEqual(stream[1][0]["fallback"].source, 2)
    self.assertEqual(stream[1][0]["minimum"].source, 1)
    self.assertIsNone(stream[2][0]["face"])
    self.assertEqual(stream[2][0]["fallback"].source, 2)
    self.assertEqual(stream[2][0]["minimum"].source, 1)
    self.assertEqual(stream[3][0]["minimum"].source, 4)
    self.assertEqual(ps.select([None, None]), (None, None))

  def test_invalid_geometry(self):
    with self.assertRaises(ValueError):
      ps.cells(np.zeros((1, 2)))
    with self.assertRaises(ValueError):
      ps.project(np.array([[1., 0., np.nan]]), 1, .3)
    with self.assertRaises(ValueError):
      ps.station(1, True, [None, None], None, None, None)
    self.assertIsNone(ps.project(np.array([[0., 0., 2.], [.5, 0., 20.1], [-1.21, 0., 4.]]), 2, .5))

  def test_oriented_footprint(self):
    vertices = np.array([[1.2, 5.], [1.8, 5.6], [1.2, 6.2], [.6, 5.6]])
    self.assertAlmostEqual(gt.front(vertices), 5.3)
    self.assertIsNone(gt.front(vertices+[1., 0.]))
    scene = view_camera.actors([(1.25, 1.7, 6., 1.7, .8, .8, .0, 1)])
    labels = np.zeros((1, 11))
    labels[0, [1, 6, 7, 8]] = [10, 1.25, 1.7, 6.]
    f = gt.truth(labels, scene)
    self.assertIsNone(f.person)
    self.assertEqual(f.box_pid, 10)
    self.assertAlmostEqual(f.box_gap, 4.1)

  def test_gap_and_change_of_identity(self):
    actors = [person(1, 0., 7.), person(2, .4, 11.), None, person(3, .3, 6.), None, person(3, 0., 5.)]
    actors += [None]*11+[person(4, 0., 9.)]
    pose = np.repeat(np.eye(4)[None], len(actors), axis=0)
    pose[:, 2, 3] = np.arange(len(actors))*.25
    events = list(gt.transitions([truth(p) for p in actors], pose))
    self.assertEqual([v.event for t, v in events], ["switch", "follow", "return"])
    self.assertAlmostEqual(events[0][1].change, 4.25)
    self.assertAlmostEqual(events[1][1].change, -4.5)
    self.assertAlmostEqual(events[2][1].change, -.5)

  def test_broad_expiry_and_duplicate_source(self):
    grid, poses = blank(12)
    stamp(grid, 1, 0., 11.)
    stamps = [0, 1, 2, 3, -1, 4, 5, 6, 7, 8, 9, 10]
    depths = ["-"]+["550"]*11
    depths[4] = "-"
    received = {t: (i, candidate) for t, i, candidate in broad.pairs(grid, poses, stamps, depths, 2)}
    self.assertEqual(received[3][1], {"face": 9., "broad": 4., "both": 4., "linked": 4.})
    self.assertNotIn(6, received)
    self.assertEqual(received[9][0], 6)
    self.assertEqual(received[9][1]["linked"], 4.)
    self.assertIsNone(received[10][1]["linked"])
    stamps[6] = 4
    with self.assertRaises(ValueError):
      list(broad.pairs(grid, poses, stamps, depths, 2))

  def test_miss_boundaries(self):
    grid, poses = blank(9)
    for t in (1, 4, 8):
      stamp(grid, t, 0., 9.)
    rows = [score.Sample(0, t, False, truth(person(1 if t < 6 else 2, 0., 9.)), None, predictions, False)
            for t, predictions in enumerate(ps.stream(grid, poses, poses), 1)]
    gaps = [r for r in score.losses(rows) if not r["delay"]]
    self.assertEqual([(r["start"], r["end"]) for r in gaps], [(2, 3), (5, 5), (6, 7)])
    self.assertIsNone(gaps[1]["after"])
    self.assertIsNone(gaps[2]["before"])


def table(name):
  return read("parallax_station_"+name)


def classify(row, method, field):
  if not row[method]:
    return "missing"
  delta = float(row[method])-float(row[field])
  return "early" if delta < -.75 else "late" if delta > .75 else "within"


class TestEvidence(unittest.TestCase):
  def test_sources_and_totals(self):
    sources = table("source")
    prior = {r["seq"]: r for r in read("parallax_edge_summary") if r["mode"] == "sync" and r["edge"] == "1216"}
    self.assertEqual(len(sources), len(prior))
    for r in sources:
      for key in ("frames", "positive", "people", "surface", "surface_hit", "empty", "empty_surface"):
        self.assertEqual(r[key], prior[r["seq"]][key])
    self.assertEqual([sum(int(r[k]) for r in sources) for k in ("frames", "positive", "box", "switches", "type_clear", "clear_history")],
                     [2717, 734, 809, 28, 1310, 1070])
    rows = table("summary")
    self.assertEqual(len({(r["delay"], r["group"], r["method"]) for r in rows}), 3*8*7)
    for r in rows:
      self.assertEqual(int(r["frames"]), int(r["missing"])+int(r["present"]))
      self.assertEqual(int(r["present"]), sum(int(r[k]) for k in ("early", "within", "late")))
      self.assertLessEqual(int(r["late3"]), int(r["late"]))
    for r in table("controls"):
      for k in ps.METHODS:
        self.assertLessEqual(int(r[k]), int(r["frames"]))
      self.assertEqual(r["fallback"], r["minimum"])

  def test_audit_half_second(self):
    ledger = table("ledger")
    self.assertEqual(len({(r["seq"], r["t"]) for r in ledger}), 809)
    self.assertEqual(sum(bool(r["id"]) and r["id"] != r["box_id"] for r in ledger), 50)
    for method in ("raw", "face", "minimum", "fallback"):
      for target, group in (("gap", "all"), ("box", "box")):
        counts = Counter(classify(r, method, target) for r in ledger if r[target])
        summary, = [r for r in table("summary") if (r["group"], r["method"], r["delay"]) == (group, method, "5")]
        for key in ("missing", "within", "early", "late"):
          self.assertEqual(counts[key], int(summary[key]))
    for r in ledger:
      if r["face"]:
        self.assertEqual(r["face"], r["fallback"])
      if r["age"]:
        self.assertTrue(5 <= int(r["age"]) <= 10)
        self.assertLessEqual(float(r["minimum"]), float(r["fallback"]))

  def test_changes_and_gaps(self):
    for d, missing in zip(("0", "2", "5"), (12, 23, 46), strict=True):
      events = [r for r in table("changes") if r["delay"] == d]
      self.assertEqual(Counter(r["event"] for r in events), {"switch": 25, "follow": 3})
      self.assertEqual(sum(float(r["shift"]) < -.75 for r in events), 8)
      self.assertEqual(sum(float(r["shift"]) > .75 for r in events), 10)
      for r in events:
        self.assertAlmostEqual(float(r["target"])-float(r["old_mapped"]), float(r["shift"]), delta=.000011)
      gaps = [r for r in table("losses") if r["delay"] == d]
      self.assertEqual(sum(int(r["n"]) for r in gaps), missing)
      for r in gaps:
        self.assertEqual(int(r["n"]), int(r["end"])-int(r["start"])+1)
        self.assertEqual(int(r["n"]), sum(int(r[k]) for k in ("missing", "early", "within", "late")))
    example, = [r for r in table("losses") if (r["seq"], r["id"], r["delay"]) == ("19", "83", "5")]
    self.assertEqual((example["start"], example["end"], example["late"]), ("1031", "1033", "3"))
    self.assertGreater(float(example["after"])-float(example["target_at_return"]), 8.)

  def test_matched_broad(self):
    groups = table("broad")
    self.assertEqual(len(groups), 24)
    for r in groups:
      self.assertEqual(sum(int(r[k]) for k in ("missing", "early", "within", "late")), int(r["positive"]))
      if r["group"] == "slow" and r["delay"] == "0":
        self.assertEqual((r["receipts"], r["aged"]), ("990", "462"))
    for r in table("examples"):
      self.assertIn(int(r["t"])-int(r["capture"])-int(r["delay"]), (0, 1))
      available = [float(r[k]) for k in ("face", "broad") if r[k]]
      self.assertEqual(float(r["both"]) if r["both"] else None, min(available, default=None))
      if r["linked"]:
        self.assertEqual(r["linked"], r["both"])

  def test_linked_costs(self):
    rows = table("broad")
    for r in rows:
      if r["method"] != "linked":
        continue
      reference, = [x for x in rows if (x["delay"], x["group"], x["method"]) == (r["delay"], r["group"], "face")]
      for field in ("receipts", "positive", "clear", "aged"):
        self.assertEqual(r[field], reference[field])
      self.assertGreaterEqual(int(r["extras"]), int(reference["extras"]))
      # An accepted line may only move closer, never disappear or move farther.
      for k in ("within_late", "within_missing", "late_missing"):
        self.assertEqual(r[k], "0")
      for k in ("early", "within", "late", "missing"):
        delta = sum(int(v) for f, v in r.items() if f.endswith("_"+k))-sum(int(v) for f, v in r.items() if f.startswith(k+"_"))
        self.assertEqual(int(r[k]), int(reference[k])+delta)
      if r["delay"] == "5" and r["group"] == "all":
        self.assertEqual([int(r[k]) for k in ("positive", "missing", "late", "late3", "within_early", "extras")],
                         [712, 38, 9, 8, 45, 177])
