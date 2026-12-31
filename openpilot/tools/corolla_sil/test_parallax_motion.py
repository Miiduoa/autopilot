"""Causality, ego-motion and censoring checks for the offline surface study."""
from itertools import product
import unittest

import numpy as np

from openpilot.tools.corolla_sil import parallax_audit, parallax_evidence as pe, parallax_grid as pg, parallax_motion as pm, pixel_depth as pd
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


def grid(*xs):
  frame = np.zeros((len(pg.X), len(pd.Z)), dtype=np.float32)
  for x in xs:
    frame[round(x*10)+pg.RADIUS, 8] = .05
  return frame


def translated(x):
  pose = np.eye(4)
  pose[0, 3] = x
  return pose


def track(xs, ego=None):
  sensor = pm.Tracker()
  if ego is None:
    ego = np.zeros(len(xs))
  return [sensor.step(grid() if x is None else grid(x), translated(e)) for x, e in zip(xs, ego, strict=True)]


def people(xs):
  rows = np.zeros((len(xs), 11))
  rows[:, 0] = np.arange(len(xs))
  rows[:, 1] = 8
  rows[:, 6] = xs
  rows[:, 8] = 10.
  return rows


class TestParallax(unittest.TestCase):
  def test_central_grid_and_external_surfaces(self):
    rng = np.random.default_rng(548)
    x, y, z = rng.uniform([-6.2, -.15, 2.5], [6.2, 1.05, 20.5], size=(20000, 3)).T
    grid0 = pd.support(x, y, z, 5000.)
    wide = pd.support(x, y, z, 5000., radius=pg.RADIUS)
    np.testing.assert_array_equal(pg.X[pg.MIDDLE], pd.X)
    np.testing.assert_array_equal(wide[pg.MIDDLE], grid0)
    self.assertGreater(wide[:30].max(), 0.)

  def test_invalid_extent(self):
    a = np.ones(3)
    for radius in (0, False, -1, 12.5, 101):
      with self.assertRaises(ValueError):
        pd.support(a, a, a, 1., radius=radius)

  def test_gaps_and_values(self):
    bad = grid()
    bad[0, 0] = np.nan
    for v in (bad, -grid(0.), grid()[:-1]):
      with self.assertRaises(ValueError):
        pm.peaks(v)
    for pose in (np.eye(3), -np.eye(4), np.diag([-1., 1., 1., 1.]), np.diag([2., 1., 1., 1.])):
      with self.assertRaises(ValueError):
        pm.Tracker().step(grid(), pose)

  def test_deterministic_suppression(self):
    g = grid(-.4, 0., .4, .5)
    g[60, 8] = .1
    g[60, 11:13] = .08
    np.testing.assert_allclose(pm.peaks(g), [[0., .45, 5.], [0., .45, 6.], [.5, .45, 5.]])
    self.assertEqual(pm.peaks(grid()).shape, (0, 3))

  def test_one_to_one(self):
    self.assertEqual(pm.associate(np.array([[.1, .2, .3], [.1, np.inf, .4]])), {0: 0, 2: 1})
    self.assertEqual(pm.associate(np.array([[np.inf]])), {})

  def test_direction_speed_and_depth(self):
    for sign in (-1., 1.):
      series = track(sign*np.array([3., 2.9, 2.8, 2.7]))
      self.assertTrue(all(len(s.entering()[0]) == 0 for s in series[:3]))
      sample = series[-1]
      np.testing.assert_allclose(sample.velocity[0], [-sign, 0., 0.], atol=1e-10)
      np.testing.assert_allclose(sample.entering()[1], [[sign*1.2, 5.]])
      self.assertEqual(len(sample.entering(1.)[0]), 0)

  def test_stationary_departing_or_excessive_speed(self):
    for xs in ([1.8]*5, [1.8, 1.9, 2., 2.1], [3.5, 3.1, 2.7, 2.3], [1.6, 1.4, 1.2, 1.]):
      self.assertEqual(len(track(xs)[-1].entering()[0]), 0)

  def test_ego_translation_imitation(self):
    xs = [2.8, 2.6, 2.4, 2.2]
    fixed = track(xs)[-1]
    corrected = track(xs, [0., .2, .4, .6])[-1].local(translated(.6))
    self.assertEqual(len(fixed.entering()[0]), 1)
    self.assertEqual(len(corrected.entering()[0]), 0)
    np.testing.assert_allclose(corrected.xyz, fixed.xyz)
    np.testing.assert_allclose(corrected.velocity, 0., atol=1e-9)

  def test_missing_samples_do_not_fill(self):
    events = track([2.3, 2.2, None, 2., 1.9, None, None, 1.6])
    self.assertEqual(len(events[2].ids), 0)
    self.assertEqual(events[4].ids[0], events[0].ids[0])
    self.assertEqual(events[4].size[0], 4)
    self.assertNotEqual(events[-1].ids[0], events[0].ids[0])
    self.assertEqual(events[-1].size[0], 1)

  def test_no_future_leak_or_stale_history(self):
    prefix = np.arange(4., 2., -.2)
    a, b = track([*prefix, 2.]), track([*prefix, 2.6])
    for first, second in zip(a[:-1], b[:-1], strict=True):
      for field in ("ids", "size", "xyz", "velocity"):
        np.testing.assert_array_equal(getattr(first, field), getattr(second, field))
    self.assertEqual(b[-2].size[0], pm.HISTORY)

  def test_match_limits(self):
    sample = track([1.2])[-1]
    rows = people([1.3, 1.4, 2.])
    rows[:, 8] = 5.
    self.assertEqual(pe.pair(sample, rows), {0: 0})
    rows[:, 8] = 6.
    self.assertEqual(pe.pair(sample, rows), {})

  def test_censoring(self):
    poses = np.tile(np.eye(4), (22, 1, 1))
    rows = people([2.]*20+[1., 0.])
    self.assertEqual(pe.future(poses, rows)[0, 8], "in")
    self.assertEqual(pe.future(poses, np.delete(rows, 8, axis=0))[0, 8], "unknown")
    self.assertEqual(pe.future(poses, people([2.]*21))[0, 8], "out")
    self.assertEqual(pe.future(poses, people([2.]*20))[0, 8], "unknown")
    poses[20:, 0, 3] = 2.
    self.assertEqual(pe.future(poses, rows)[0, 8], "out")
    rows[1, 0] = rows[0, 0]
    with self.assertRaises(ValueError):
      pe.future(poses, rows)

  def test_crop(self):
    self.assertEqual(parallax_audit.overlap([0, 0, 1046, 100, 1066, 120]), .5)
    self.assertEqual(parallax_audit.overlap([0, 0, 81, 100, 96, 120]), 0.)
    with self.assertRaises(ValueError):
      parallax_audit.overlap([0, 0, 50, 25, 45, 200])


class TestParallaxEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.rows = read("parallax_summary")
    cls.incoming = read("parallax_incoming")

  def total(self, mode, *columns):
    return tuple(sum(int(r[k]) for r in self.rows if r["mode"] == mode) for k in columns)

  def test_full_matrix_and_central_reproduction(self):
    self.assertEqual(len(self.rows), len(pe.MODES)*len(pd.LEFT))
    self.assertEqual({(int(r["seq"]), r["mode"]) for r in self.rows}, set(product(pd.LEFT, pe.MODES)))
    previous = read("pixel_summary")
    for row in self.rows:
      prior, = [r for r in previous if r["seq"] == row["seq"] and r["lag"] == str(int(row["mode"] == "skew"))
                and r["cohort"] == "all" and r["rule"] == "any"]
      for a, b in (("surface", "alert"), ("surface_hit", "detected"), ("empty_surface", "empty_alert")):
        self.assertEqual(row[a], prior[b])
      for k in ("frames", "positive", "empty", "people", "no_ped"):
        self.assertEqual(row[k], prior[k])

  def test_motion_tradeoff(self):
    self.assertEqual(self.total("sync", "positive", "surface_hit", "motion_hit"), (734, 722, 511))
    self.assertEqual(self.total("sync", "empty", "empty_surface", "empty_motion", "empty_extra"), (1310, 110, 6, 29))
    self.assertEqual(self.total("sync", "repeat", "switches"), (4529, 76))

  def test_forecast_accounting(self):
    for mode in pe.MODES:
      self.assertEqual(self.total(mode, "in", "out", "unknown"), (714, 3156, 1451))
    for row in self.rows:
      for group in ("in", "out", "unknown"):
        self.assertLessEqual(int(row[group+"_hit"]), int(row[group+"_pair"]))
        self.assertLessEqual(int(row[group+"_pair"]), int(row[group]))
      self.assertLessEqual(sum(int(row[k+"_hit"]) for k in ("in", "out", "unknown")), int(row["forecasts"]))
    for mode, expected in zip(pe.MODES, [(338, 61, 2), (16, 36, 50), (365, 82, 40), (352, 109, 4)], strict=True):
      self.assertEqual(self.total(mode, "in_hit", "out_hit", "no_ped_extra"), expected)

  def test_incoming_counts(self):
    self.assertEqual(len(self.incoming), 714)
    self.assertEqual(len({(r["seq"], r["frame"], r["id"]) for r in self.incoming}), 714)
    self.assertEqual(len({(r["seq"], r["id"]) for r in self.incoming}), 45)
    self.assertEqual(len({(r["seq"], r["id"]) for r in self.incoming if r["predicted"] == "1"}), 32)
    for row in self.incoming:
      if int(row["predicted"]):
        self.assertTrue(row["track"])
        self.assertGreaterEqual(abs(float(row["vx"])), .45)
    for row in self.rows:
      if row["mode"] == "sync":
        samples = [r for r in self.incoming if r["seq"] == row["seq"]]
        self.assertEqual(len(samples), int(row["in"]))
        self.assertEqual(sum(int(r["predicted"]) for r in samples), int(row["in_hit"]))

  def test_visibility(self):
    rows = read("parallax_crop")
    total = {r["view"]: r for r in rows if r["seq"] == "all"}
    for view, row in total.items():
      for field in ("samples", "paired", "predicted", "occluded"):
        self.assertEqual(int(row[field]), sum(int(r[field]) for r in rows if r["view"] == view and r["seq"] != "all"))
    self.assertEqual([int(total[k]["samples"]) for k in ("full", "partial", "none")], [664, 48, 2])
    self.assertEqual(int(total["full"]["predicted"]), 326)

  def test_donors(self):
    rows = read("parallax_control")
    self.assertEqual(len(rows), 42)
    self.assertTrue(all(int(r["surface"]) for r in rows))
    self.assertEqual([r["frame"] for r in rows if int(r["moving"])], ["990", "991"])
    self.assertEqual([int(r["frame"]) for r in rows if r["matched"] == "83"], list(range(1009, 1015)))
