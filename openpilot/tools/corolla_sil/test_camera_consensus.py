"""Check timing, signs, denominators, and failures of cross-view comparison."""
from itertools import product
import unittest

import numpy as np

from openpilot.tools.corolla_sil import camera_check as extra, camera_consensus as cc, camera_lag as lag, camera_stereo
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


def observed(n=84):
  images = np.random.default_rng(8).integers(0, 256, size=(n, 128, 256), dtype=np.uint8)
  return np.stack((images, images), axis=1)


class TestCameraComparison(unittest.TestCase):
  def test_causal_endpoints_and_signed_lags(self):
    views = observed()
    grids, bands = cc.energy(views, False), cc.energy(views, True)
    self.assertEqual(grids.shape, (83, 2, 8, 8))
    self.assertEqual(bands.shape, (83, 2, 16, 1))
    for arm, (left, right) in lag.ONGOING.items():
      predictions = cc.estimates(grids, bands, left, right)
      for series in predictions.values():
        self.assertEqual(len(series), len(views) - 25)
        np.testing.assert_array_equal(series, left - right)
      baseline = lag.sustained(views, arm)
      signed = [r["lag"] if r["correlated"] else 0 for r in baseline if r["frame"] >= 25]
      np.testing.assert_array_equal(predictions["short"], signed)

  def test_vote_and_no_signal(self):
    self.assertEqual(cc.vote(np.array([3] * 7 + [-3] * 5))[0], 0)
    self.assertEqual(cc.vote(np.array([3] * 8 + [-3] * 4))[0], 3)
    self.assertEqual(cc.vote(np.array([-1] * 8 + [0] * 4))[0], -1)
    grid = cc.energy(np.zeros((26, 2, 128, 256), dtype=np.uint8), False)
    for series in cc.estimates(grid, grid, 1, 0).values():
      np.testing.assert_array_equal(series, [0])
    with self.assertRaises(ValueError):
      cc.estimates(grid, grid[:-1], 0, 0)

  def test_transition_and_no_future_access(self):
    views = observed()
    edit = views.copy()
    edit[41:, 0] = 0
    for arm, (left, right) in lag.ONGOING.items():
      values = extra.transition(views, 30, arm)
      edited = extra.transition(edit, 30, arm)
      # Check the same 47-frame observation interval with an independent stream.
      replay = views.copy()
      replay[30:55, 0] = views[30-left:55-left, 0]
      replay[30:55, 1] = views[30-right:55-right, 1]
      repeated = cc.estimates(cc.energy(replay, False), cc.energy(replay, True), 0, 0)
      for name, series in values.items():
        self.assertEqual(len(series), 47)
        np.testing.assert_array_equal(series[:11], edited[name][:11])
        np.testing.assert_array_equal(series, repeated[name][5:52])
        self.assertEqual(series[24], left - right)
        self.assertEqual(series[-1], 0)
    for start in (24, 38):
      with self.assertRaises(ValueError):
        extra.transition(views, start, "delay3")


METHODS = ("short", "vote", "long", "bands")


class TestCameraComparisonTables(unittest.TestCase):
  def test_splits_and_onset_scores(self):
    self.assertFalse(set(lag.STARTS) & set(extra.STARTS))
    for name, keys in (("camera_consensus", lag.STARTS), ("camera_check", extra.STARTS)):
      rows = read(name)
      expected = set(product(keys, lag.ONGOING, METHODS, ("True", "False")))
      totals = {}
      for r in rows:
        k, arm, method, stop = int(r["seq"]), r["arm"], r["method"], r["near_stop"]
        expected.remove((k, arm, method, stop))
        n, alerts, exact = (int(r[c]) for c in ("frames", "alerts", "exact"))
        self.assertTrue(0 <= exact <= alerts <= n)
        self.assertEqual(alerts, exact + int(r["other"]))
        if arm in ("clean", "both3"):
          self.assertEqual(exact, 0)
        for count, c in ((alerts, "first_alert"), (exact, "first_exact")):
          self.assertEqual(bool(count), bool(r[c]))
          if count:
            self.assertTrue(25 <= int(r[c]) < len(camera_stereo.LEFT[k].frames))
        if exact:
          self.assertLessEqual(int(r["first_alert"]), int(r["first_exact"]))
        totals[k, arm, method] = totals.get((k, arm, method), 0) + n
      self.assertFalse(expected)
      for (k, _, _), n in totals.items():
        self.assertEqual(n, len(camera_stereo.LEFT[k].frames) - 25)
      for arm, counts in {
        "clean": (439, 94) if name == "camera_consensus" else (119, 0),
        "delay3": (385, 1259) if name == "camera_consensus" else (118, 354),
      }.items():
        column = "alerts" if arm == "clean" else "exact"
        for method, count in zip(("short", "bands"), counts, strict=True):
          self.assertEqual(sum(int(r[column]) for r in rows if r["arm"] == arm and r["method"] == method), count)

  def test_published_transition_traces(self):
    rows = read("camera_transition")
    expected = {(k, t, arm, m) for k, starts in extra.STARTS.items() for t in starts for arm in lag.ONGOING for m in METHODS}
    for row in rows:
      key, onset, arm, method = int(row["seq"]), int(row["onset"]), row["arm"], row["method"]
      expected.remove((key, onset, arm, method))
      left, right = lag.ONGOING[arm]
      a, b = ([int(v) for v in row[c].split()] for c in ("fault_lags", "restored_lags"))
      self.assertEqual((len(a), len(b)), (25, 22))
      self.assertTrue(set(a + b) <= set(cc.OFFSETS))
      self.assertEqual(sum(bool(x) for x in b), int(row["restored_alerts"]))
      for count, first, indices in (("alerts", "first_alert", [i for i, x in enumerate(a) if x]),
                                    ("exact", "first_exact", [i for i, x in enumerate(a) if x and x == left - right])):
        self.assertEqual(len(indices), int(row[count]))
        self.assertEqual(str(indices[0]) if indices else "", row[first])
    self.assertFalse(expected)
    chosen = [r for r in rows if r["method"] == "bands" and r["arm"] == "delay3"]
    self.assertEqual([int(r["first_exact"]) for r in chosen], [12, 14, 16, 11, 11])
    self.assertEqual(sum(int(r["restored_alerts"]) for r in chosen), 31)
