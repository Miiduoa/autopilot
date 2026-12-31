"""Independent checks for visibility, time boundaries, side ledgers and persistent blind spots."""
from collections import Counter
import unittest

import numpy as np

from openpilot.tools.corolla_sil import parallax_side as side, parallax_side_block as block, parallax_side_observe as obs
from openpilot.tools.corolla_sil import parallax_side_patch as patch
from openpilot.tools.corolla_sil import parallax_side_score as score, view_camera
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read

LEFT = np.array([[710., 0., 600., 0.], [0., 710., 180., 0.], [0., 0., 1., 0.]])
RIGHT = LEFT.copy()
RIGHT[0, 3] = -380.


def box(x, z, length=.6):
  return (x, 1.7, z, 1.7, .6, length, 0., True)


class TestGeometry(unittest.TestCase):
  def test_margins(self):
    for n in (5, 10):
      self.assertEqual(side.faces(n).shape, (10*n*n, 3))
      for x, z, expected in [(0., 5., "V"), (-3., 5., "M"), (-4., 5., "L"), (5., 5., "R"), (7., 5., "X"), (0., 2.5, "D")]:
        case = side.assess(view_camera.actors([box(x, z)]), 0, LEFT, RIGHT, n)
        self.assertEqual(case.stage, expected)
        self.assertEqual(case.clear, case.searched)
        if expected in "MD":
          self.assertTrue(case.left_free and case.right_free)
        if expected == "X":
          self.assertEqual(case.device, 10)
    for n in (1, 25):
      with self.assertRaises(ValueError):
        side.faces(n)

  def test_occluder(self):
    objects = {10: box(0., 5.), 20: box(0., 3., 2.), 30: box(0., 7., 2.)}
    self.assertEqual(block.blockers(objects, 10, LEFT, RIGHT), [20])
    scene = view_camera.actors(list(objects.values()))
    i = side.identify(scene, [0]*6+[0., 1.7, 5.])
    case = side.assess(scene, i, LEFT, RIGHT)
    self.assertEqual((case.stage, case.clear, case.left_free, case.right_free, case.device), ("H", 0, False, False, 0))
    self.assertGreater(case.searched, 0)
    with self.assertRaises(ValueError):
      side.identify(view_camera.actors([objects[10]]*2), [0]*6+[0., 1.7, 5.])
    with self.assertRaises(ValueError):
      side.assess(view_camera.actors([box(0., .2)]), 0, LEFT, RIGHT)

  def test_windows(self):
    person = np.zeros((7, 11))
    person[:, 0] = np.arange(7)
    person[:, 6] = [-2., -2., -1.2, 1.2, 1.21, 1.21, 0.]
    person[:, 8] = [8., 7., 7., 7., 7., 7., 7.]
    self.assertEqual([(name, len(rows), before, after, len(tail)) for name, rows, before, after, tail in obs.episodes(person)],
                     [("L", 1, "far", "mid", 2), ("R", 2, "mid", "mid", 1)])
    with self.assertRaises(ValueError):
      list(obs.episodes(np.delete(person, 3, axis=0)))

  def test_lag_boundary(self):
    for lead in range(7):
      row = {"seq": 1, "id": 1, "side": "L", "start": 10, "end": 15, "before": "far", "stage": "V"*6, "peak": "0"*(6-lead)+"2"*lead,
             "alarm": "1"*6, "mid_peak": "01", "mid_alarm": "11"}
      result = score.entry(row)
      self.assertEqual((result["enter"], result["mid_peak"], result["mid_alarm"]), (16, 17, 16))
      self.assertEqual((result["lead"], result["early2"], result["early5"]), (lead or None, int(lead > 2), int(lead > 5)))


class TestEvidence(unittest.TestCase):
  def setUp(self):
    self.windows = read("parallax_side_windows")

  def test_totals(self):
    rows = read("parallax_side_summary")
    self.assertEqual(len({(r["seq"], r["side"]) for r in rows}), 42)
    self.assertEqual(len(self.windows), 126)
    self.assertEqual(len({(r["seq"], r["id"]) for r in self.windows}), 111)
    totals = Counter()
    for r in rows:
      windows = [w for w in self.windows if (w["seq"], w["side"]) == (r["seq"], r["side"])]
      self.assertEqual(len(windows), int(r["episodes"]))
      stages = "".join(w["stage"] for w in windows)
      self.assertEqual(len(stages), int(r["frames"]))
      for c in side.CODES:
        self.assertEqual(stages.count(c), int(r[c]))
      signals = "".join(w["peak"] for w in windows)
      self.assertEqual(sum(c != "-" for c in signals), int(r["usable"]))
      self.assertEqual(sum(c in "12" for c in signals), int(r["pair"]))
      self.assertEqual(signals.count("2"), int(r["forecast"]))
      totals.update({k: int(v) for k, v in r.items() if k not in ("seq", "source", "side")})
    for key, value in {"frames": 2217, "usable": 2031, "pair": 1438, "forecast": 107, "V": 1884, "shared_blind": 297, "shared_hidden": 71,
                       "blind_pair": 35, "hidden_pair": 34, "from_mid": 17, "to_mid": 12, "dense_change": 45, "blind_wide": 242}.items():
      self.assertEqual(totals[key], value, key)
    self.assertFalse(any(w["before"] == w["after"] == "mid" for w in self.windows))

  def test_outages(self):
    actual, expected = set(), set()
    for r in read("parallax_side_outages"):
      start, end = int(r["start"]), int(r["end"])
      self.assertEqual(end-start+1, int(r["frames"]))
      for t in range(start, end+1):
        key = (r["seq"], r["id"], t, r["kind"])
        self.assertNotIn(key, actual)
        actual.add(key)
    for w in self.windows:
      for j, (a, b, peak) in enumerate(zip(w["stage"], w["dense"], w["peak"], strict=True)):
        time = (w["seq"], w["id"], int(w["start"])+j)
        if "V" not in (a, b):
          expected.add((*time, "blind"))
        if a == b == "H":
          expected.add((*time, "hidden"))
        if peak == "0":
          expected.add((*time, "unpaired"))
    self.assertEqual(actual, expected)
    blockers = read("parallax_side_blockers")
    self.assertEqual({(b["seq"], b["id"], int(b["frame"]), "hidden") for b in blockers}, {k for k in actual if k[-1] == "hidden"})
    self.assertEqual(Counter(b["sufficient"] for b in blockers), {"0": 5, "1": 62, "2": 4})
    seq = [r for r in blockers if r["seq"] == "19" and r["id"] == "57"]
    self.assertEqual([r["occluders"] for r in seq], ["Pedestrian#56"]*9+["Pedestrian#68"]*6)

  def test_entries(self):
    entries = read("parallax_side_entries")
    self.assertEqual(len(entries), 12)
    for r, w in zip(entries, (w for w in self.windows if w["after"] == "mid"), strict=True):
      self.assertEqual(r, {k: "" if v is None else str(v) for k, v in score.entry(w).items()})
    self.assertEqual([sum(int(r[k]) for r in entries) for k in ("early2", "early5")], [10, 7])
    person = next(r for r in entries if r["seq"] == "19" and r["id"] == "86")
    self.assertEqual((person["forecast"], person["enter"], person["mid_peak"], person["mid_alarm"]), ("", "937", "946", "937"))

  def test_slow_coverage(self):
    summary = read("parallax_side_slow")
    expected = {(r["seq"], r["group"]): int(r["n"]) for r in read("parallax_near_summary") if r["group"] in ("all", "patch")}
    self.assertEqual({(r["seq"], r["group"]): int(r["receipts"]) for r in summary}, expected)
    for group, values in (("all", [990, 362, 777, 82, 49, 76]), ("patch", [163, 16, 35, 9, 0, 0])):
      totals = [sum(int(r[k]) for r in summary if r["group"] == group) for k in ("receipts", "side", "people", "blind", "any_mid", "mid")]
      self.assertEqual(totals, values)
    rows = read("parallax_side_patch")
    self.assertEqual(len({(r["seq"], r["t"]) for r in rows}), 16)
    self.assertEqual(Counter(r["within20"] for r in rows), {"end": 33, "side": 2})
    self.assertTrue(all(abs(float(r["x"])) > 2.4 for r in rows))
    for r in rows:
      seq, pid, t = r["seq"], r["id"], int(r["t"])
      w, = [w for w in self.windows if w["seq"] == seq and w["id"] == pid and int(w["start"]) <= t <= int(w["end"])]
      self.assertEqual(r["within20"], patch.follow(w, t))
      self.assertEqual(r["stage"], w["stage"][t-int(w["start"])])
    episode = {"start": 0, "end": 20, "after": "mid"}
    self.assertEqual((patch.follow(episode, 0), patch.follow(episode, 1)), ("side", "mid"))
    with self.assertRaises(ValueError):
      patch.follow(episode, 21)
