"""Analytic checks, source isolation and saved evidence consistency. No camera archives needed."""
from collections import Counter
from itertools import product
import unittest

import numpy as np

from openpilot.tools.corolla_sil import parallax_grid as pg, parallax_reach as pr, parallax_reach_score as score, pixel_depth as pd, view_camera
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


def start(x, z, k, image=True, peak=True):
  path = np.zeros((k+1, 3))
  path[:, 2] = 5.
  path[:, 0] = np.linspace(-2., -1.2, k+1)
  found = pr.Peak(x, z, False, tuple(pr.reachable(x, z, v) for v in pr.SPEEDS)) if peak else None
  return pr.Start(0, 1, 0, False, image, False, 0, found, False, path, pr.first_entry(path), np.zeros(k+1))


class TestGeometry(unittest.TestCase):
  def test_motion_relative_to_initial_camera(self):
    # World point is stationary. The second camera translates and rotates.
    pose = np.repeat(np.eye(4)[None], 2, axis=0)
    pose[1, :3, :3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
    pose[1, :3, 3] = [1., 0., 4.]
    points = np.array([[2., 1.7, 5.], [-1., 1.7, 1.]])
    self.assertEqual(pr.first_entry(pr.transform(points)), 1)
    fixed = pr.transform(points, pose)
    np.testing.assert_allclose(fixed[0], fixed[1])
    self.assertEqual(pr.first_entry(fixed), -1)
    # Changing the world origin and orientation cannot change the anchor frame.
    np.testing.assert_allclose(pr.transform(points, pose[1] @ pose), fixed)
    with self.assertRaises(ValueError):
      pr.transform(points, pose[:1])

  def test_open_depth_closed_width_and_censoring(self):
    points = np.zeros((21, 3))
    points[:, 0], points[:, 2] = 2., 7.
    points[1, [0, 2]] = [0., 8.]
    points[2, [0, 2]] = [0., 0.]
    self.assertEqual(pr.first_entry(points), 0)
    self.assertEqual(pr.first_entry(points[:-1]), -1)
    points[-1, 0] = -1.2
    self.assertEqual(pr.first_entry(points), 20)
    points[0, 0] = -1.2
    with self.assertRaises(ValueError):
      pr.first_entry(points)

  def test_envelope(self):
    for speed in pr.SPEEDS:
      for k in (1, 5, 20):
        x = 1.2+speed*k/10.
        self.assertTrue(pr.reachable(-x, 7.99, speed, k))
        self.assertFalse(pr.reachable(x+.001, 7.99, speed, k))
        self.assertFalse(pr.reachable(x, 8., speed, k))
    for speed, k in ((3., 1), (1., -1), (1., 21)):
      with self.assertRaises(ValueError):
        pr.reachable(1.4, 5., speed, k)

  def test_failures_are_exclusive(self):
    self.assertEqual(score.stage(start(-2., 5., 2, peak=False), 1.5), "miss")
    for x, z, expected in ((-2., 8., "depth"), (-4.3, 7., "width"), (-2., 7., "late_bound"), (-1.5, 7., "covered")):
      self.assertEqual(score.stage(start(x, z, 2), 1.5), expected)
    sample = start(-2., 7., 5)
    self.assertAlmostEqual(sample.inward(5), 1.6)
    self.assertAlmostEqual(sample.required(), 1.6)
    r = next(r for r in score.coverage("moving", [sample]) if r["speed"] == 2.)
    self.assertEqual((r["covered"], r["covered2"], r["covered5"]), (1, 1, 0))

  def test_prefix_and_post_hoc_matching(self):
    grid = np.zeros((3, len(pg.X), len(pd.Z)))
    grid[1, pg.RADIUS+25, 8] = pd.MIN_AREA
    poses = np.repeat(np.eye(4)[None], 3, axis=0)
    shots = list(pr.capture(grid, poses))
    grid[2] = 1.
    poses[2, 0, 3] = 12.
    again = list(pr.capture(grid, poses))
    np.testing.assert_array_equal(shots[1].reach, again[1].reach)
    self.assertTrue(shots[1].reach.all())
    self.assertFalse(shots[1].alarm)
    truth = np.zeros((1, 11))
    truth[0, [1, 6, 8]] = [42, 2.4, 5.]
    self.assertEqual(pr.match(shots[1], truth)[42].x, 2.5)
    truth[0, 6] = 0.
    self.assertFalse(pr.match(shots[1], truth))
    self.assertTrue(shots[1].reach.all())

  def test_complete_negative_horizon(self):
    shots = [pr.Capture(pr.Tracks(np.empty(0), np.empty((0, 3)), np.empty((0, 3)), np.empty(0)),
                        np.empty(0, bool), False, np.zeros((4, 0), bool))]*23
    scenes = [view_camera.actors([])]*23
    r = next(score.controls(0, scenes, shots, np.zeros(23)))
    self.assertEqual((r["all_n"], r["empty_n"]), (22, 2))
    scenes[22] = view_camera.actors([(0., 1.7, 2., 1., .6, .6, 0., 0)])
    r = next(score.controls(0, scenes, shots, np.zeros(23)))
    self.assertEqual((r["now_n"], r["empty_n"]), (21, 1))

  def test_interpolation_and_strict_depth(self):
    def crossing(x, x1, z, z1):
      return score.passage(np.array([[x, 0., z], [x1, 0., z1]]))
    self.assertAlmostEqual(crossing(2., 1., 4., 5.), .8)
    self.assertAlmostEqual(crossing(-2., 2., 1., 7.), .2)
    self.assertAlmostEqual(crossing(0., 0., 9., 7.), .5)
    self.assertIsNone(crossing(-2., -1., 8., 8.))
    self.assertIsNone(crossing(3., 2., 4., 4.))
    self.assertIsNone(crossing(-2., 0., 10., 8.))


def table(name):
  return read("parallax_reach_"+name)


class TestReachEvidence(unittest.TestCase):
  def test_anchors_and_motion_channels(self):
    clocks = table("clock")
    self.assertEqual(len(clocks), 18)
    starts = {(r["seq"], r["id"], r["t"]) for r in table("positive")}
    self.assertEqual(len(starts), len(table("positive")))
    self.assertEqual(len(starts), 232)
    n = sum(int(r["frames"]) for r in read("parallax_side_summary"))
    self.assertEqual(n, 2217)
    for r in clocks:
      self.assertEqual(sum(int(r[a+"_"+b]) for a, b in product(("in", "out", "cut"), repeat=2)), int(r["anchors"]))
      if r["group"] == "all":
        self.assertEqual(int(r["anchors"]), n)
        entries = [p for p in table("positive") if int(p[r["axis"]]) > 0]
        self.assertEqual(sum(int(p[r["other"]]) > 0 for p in entries), int(r["in_in"]))
    subject = table("subject")
    self.assertEqual((len(subject), sum(int(r["anchors"]) for r in subject)), (81, 1726))
    for r in table("speed"):
      if r["group"] != "all":
        continue
      axis = r["axis"]
      if r["step"] == "5":
        self.assertAlmostEqual(float(r["max_in"]), max(float(p[axis+"_in"]) for p in subject))
      if r["step"] == "required":
        for v in pr.SPEEDS:
          exceed = sum(float(p[axis+"_req"] or 0.) > v for p in table("positive"))
          self.assertEqual(exceed, int(r[f"in_gt_{int(v*10)}"]))

  def test_attribution_and_exposure(self):
    cases = table("cover")
    self.assertEqual(len(cases), 48)
    for r in cases:
      axis, v = r["axis"], float(r["speed"])
      self.assertEqual(int(r["anchors"]), sum(int(r[k]) for k in ("entered", "out", "censored")))
      self.assertEqual(int(r["entered"]), sum(int(r[k]) for k in ("miss", "depth", "width", "late_bound", "covered")))
      self.assertEqual(int(r["hit"]), int(r["late_bound"])+int(r["covered"]))
      if r["group"] != "stereo":
        continue
      self.assertEqual((r["anchors"], r["censored"], r["extra"]), ("2031", "1039", "0"))
      entries = [p for p in table("positive") if p["alarm"] and int(p[axis]) > 0]
      self.assertEqual(len(entries), int(r["entered"]))
      for d in (0, 2, 5):
        hits = [p for p in entries if int(p[axis]) > d and p[axis+"_measured"]]
        cover = sum(float(p[axis+"_measured"]) <= v for p in hits)
        self.assertEqual(cover, int(r["covered"+str(d or "")]))
        self.assertEqual(sum(abs(float(p["peak_x"])) <= 1.2+2*v for p in hits), int(r["hit"+str(d or "")]))
      if axis == "moving" and v == 2.5:
        self.assertEqual([int(r[k]) for k in ("entered", "miss", "depth", "width", "late_bound", "covered")],
                         [199, 32, 4, 0, 1, 162])

  def test_event_comparison(self):
    prior = read("parallax_side_entries")
    rows = table("entries")
    self.assertEqual(len(rows), 12)
    for now, old in zip(rows, prior, strict=True):
      for k in ("seq", "id", "enter"):
        self.assertEqual(now[k], old[k])
    for method, counts in (("plus", [10, 10, 7]), ("hit_10", [12, 11, 11]), ("cover_15", [11, 11, 11]), ("cover_25", [12, 11, 11])):
      self.assertEqual([sum(bool(r[method]) and int(r[method])+d < int(r["enter"]) for r in rows) for d in (0, 2, 5)], counts)

  def test_controls(self):
    data = table("controls")
    self.assertEqual(len(data), len(pd.LEFT)*4)
    for v, extra in zip(pr.SPEEDS, (331, 360, 372, 401), strict=True):
      rows = [r for r in data if float(r["speed"]) == v]
      self.assertEqual({int(r["seq"]) for r in rows}, set(pd.LEFT))
      total = Counter()
      for r in rows:
        total.update({k: int(c) for k, c in r.items() if k not in ("seq", "speed")})
        self.assertLessEqual(int(r["empty_extra"]), int(r["empty_hit"]))
        self.assertLessEqual(int(r["empty_n"]), int(r["now_n"]))
      self.assertEqual([total[k] for k in ("all_n", "all_base", "empty_n", "empty_base", "empty_extra")], [2717, 1272, 886, 37, extra])

  def test_fractional_bound(self):
    positives = table("positive")
    for r in table("continuous"):
      axis, v = r["axis"], float(r["speed"])
      self.assertEqual(r["between_only"], "0")
      cases = [p for p in positives if int(p[axis]) > 0]
      self.assertEqual(len(cases), int(r["entered"]))
      key = axis+"_fraction"
      self.assertTrue(all(0. < float(p[key]) <= int(p[axis]) for p in cases))
      self.assertEqual(sum(abs(float(p["x"])) > 1.2+v*float(p[key])/10. for p in cases), int(r["need_faster"]))
      observed = [p for p in cases if p[axis+"_measured"] and abs(float(p["peak_x"])) <= 1.2+v*float(p[key])/10.]
      for d in (0, 2, 5):
        self.assertEqual(sum(float(p[key]) > d for p in observed), int(r["covered"+str(d or "")]))
      if axis == "moving":
        count = [len({(p["seq"], p["id"]) for p in observed if float(p[key]) > d}) for d in (0, 2, 5)]
        self.assertEqual(count, {1.: [7, 6, 4], 1.5: [11, 11, 10], 2.: [11, 11, 11], 2.5: [11, 11, 11]}[v])
