"""A fixed recording cannot be assumed to represent a different path."""
from types import SimpleNamespace
import unittest

import numpy as np

from openpilot.tools.corolla_sil import focus_drift as fd
from openpilot.tools.corolla_sil.focus_pair import MODES


def fixture(delta):
  n = len(delta)
  poses = np.zeros((n, 4, 4))
  poses[:, 2, 3] = np.arange(n)
  t = .01*np.arange((n-1)*10+1)
  result = SimpleNamespace(t=t, cols={"x": np.interp(t, t[::10], np.arange(n)+delta)})
  return SimpleNamespace(poses=poses), result


class TestDrift(unittest.TestCase):
  def test_close_prefix_at_first_strict_crossing(self):
    delta = np.array([0., -1., 1., -1.01, 0., 0.])
    self.assertEqual(fd.prefix(delta, 1.), 2)
    self.assertEqual(fd.prefix(-delta, 1.), 2)
    self.assertEqual(fd.prefix(delta, 1.01), 5)
    for values, limit in (([], 1.), ([1.], 1.), ([0., np.nan], 1.), ([[0.]], 1.), ([0.], 0.), ([0.], np.inf)):
      with self.assertRaises(ValueError):
        fd.prefix(np.array(values), limit)

  def test_100hz_alignment(self):
    delta = np.array([0., .5, .7, -.2])
    scene, result = fixture(delta)
    np.testing.assert_allclose(fd.displacement(scene, result), delta)
    result.t[12] += .001
    with self.assertRaises(ValueError):
      fd.displacement(scene, result)
    scene, result = fixture(delta)
    result.cols["x"][14] = np.nan
    with self.assertRaises(ValueError):
      fd.displacement(scene, result)

  def test_cutoff_does_not_turn_a_later_hit_into_clear(self):
    self.assertEqual(fd.status(.4, .4, .5), "hit")
    self.assertEqual(fd.status(.4001, .4, .5), "truncated")
    self.assertEqual(fd.status(None, .4, .5), "truncated")
    self.assertEqual(fd.status(None, .5, .5), "clear")
    for values in ((.6, .4, .5), (-.1, .1, .5), (None, 1., .5), (np.nan, .4, .5)):
      with self.assertRaises(ValueError):
        fd.status(*values)

  def test_common_cutoff_for_both_paths_and_both_geometries(self):
    scene, a = fixture(np.array([0., 0., .7, .95, 1.1, .2]))
    _, b = fixture(np.array([0., 0., .7, 1.1, 1.3, 1.4]))
    case = SimpleNamespace(name="fixture", plans={m: int(m != "prior") for m in MODES}, scene=scene)
    before = {"contact_s": .21, "gps_contact_s": .2, "end_s": .21}
    after = {"contact_s": None, "gps_contact_s": None, "end_s": .5}
    traces = {0: ("prior", None, (before, a, None)), 1: ("extra", .2, (after, b, None))}
    rows = fd.evaluate(case, traces)
    self.assertEqual([r["mode"] for r in rows], list(MODES[1:]))
    for r in rows:
      self.assertEqual((r["m1_base_s"], r["m1_new_s"], r["m1_paired_s"]), (.3, .2, .2))
      self.assertEqual((r["m1_base"], r["m1_gps_base"], r["m1_new"]), ("truncated", "hit", "truncated"))
      self.assertEqual((r["m2_base"], r["m2_gps_base"], r["m2_new"]), ("hit", "hit", "clear"))
      self.assertTrue(r["m1_change_before_cut"])
    traces[1] = ("extra", .4, (after, b, None))
    with self.assertRaises(ValueError):
      fd.evaluate(case, traces)
