"""Cross-check temporal sensitivity against the existing paired replay evidence."""
from itertools import product
import re
import unittest

import numpy as np

from openpilot.tools.corolla_sil import occupancy_replay as replay
from openpilot.tools.corolla_sil import occupancy_time as timing
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


def spans(text):
  data = [(float(a)/1000., float(b)/1000.) for a, b in re.findall(r"\[(-?[\d.]+),(-?[\d.]+)\]", text)]
  if replay.describe(data) != text or any(a > b or a < -.3 or b > .3 for a, b in data):
    raise ValueError("Invalid lag ranges")
  return data


class TestReplayedWindows(unittest.TestCase):
  def setUp(self):
    self.rows = read("occupancy_replay")

  def test_complete_matrix_and_nominal_replay_identity(self):
    arms = {}
    for name, table in (("extended", "crossing_replay"), ("confirmed", "crossing_checked")):
      for r in read(table):
        key = r["run"], name if r["extended"] == "True" else "original"
        arms[key] = r
    for r in read("bound_replay"):
      if r["mode"] == "extended" and r["policy"] == "restore":
        arms[r["run"], "restore"] = r
    runs = {run for run, _ in arms}
    self.assertEqual((len(arms), len(runs), len(self.rows)), (624, 156, 936))
    expected = set(product(runs, ("integrated", "gps"), replay.PAIRS))
    seen = {}
    for r in self.rows:
      expected.remove((r["run"], r["pose"], (r["before"], r["after"])))
      for role, part in (("before", "prior"), ("after", "final")):
        key = r["run"], r[role]
        ref = arms[key]
        for k in replay.IDENTITY:
          self.assertEqual(r[k], ref[k])
        mask = r[part+"_mask"]
        contact = ref["gps_contact" if r["pose"] == "gps" else "contact"]
        self.assertEqual(mask[3], str(int(contact == "True")))
        data = spans(r[part+"_ms"])
        self.assertEqual(mask, "".join(str(int(timing.includes(data, j/10.))) for j in range(-3, 4)))
        self.assertEqual(seen.setdefault((*key, r["pose"]), data), data)
        if r["method"].startswith("control"):
          self.assertEqual(data, [])
    self.assertFalse(expected)
    self.assertEqual(len(seen), 1248)

  def test_every_added_and_removed_witness(self):
    for r in self.rows:
      a, b = spans(r["prior_ms"]), spans(r["final_ms"])
      for k, first, other in (("added", b, a), ("removed", a, b)):
        delta = timing.excess(first, other)
        self.assertAlmostEqual(sum(1000*(v-u) for u, v in delta), float(r[k+"_ms"]), delta=.00001)
        fields = [r[k+"_"+f] for f in ("lag_ms", "time_s", "person", "type", "speed_kph")]
        self.assertTrue(all(bool(x) == bool(delta) for x in fields))
        if delta:
          lo, hi = max(delta, key=lambda pair: pair[1]-pair[0])
          self.assertAlmostEqual((lo+hi)*500, float(fields[0]), delta=.00001)
          lag = float(fields[0])*.001
          self.assertTrue(timing.includes(first, lag))
          self.assertFalse(timing.includes(other, lag))
          limit = (int(r["end"]) - int(r["start"]))*.1
          self.assertTrue(0. <= float(fields[1]) <= limit)
          self.assertTrue(-.00001 <= float(fields[1])-lag <= limit+.00001)
          self.assertGreaterEqual(float(fields[4]), 0.)

  def test_series_agree_only_at_the_sampled_times(self):
    for pose in ("integrated", "gps"):
      for name, expected in (("extended", {"104", "111"}), ("confirmed", {"104"}), ("restore", {"85", "88"})):
        rows = [r for r in self.rows if r["after"] == name and r["pose"] == pose]
        exposed = {r["run"] for r in rows if float(r["added_ms"]) > 0}
        self.assertEqual(exposed, expected)
        if name == "restore":
          self.assertTrue(all(r["prior_mask"] == r["final_mask"] and not float(r["removed_ms"]) for r in rows))
    r, = [r for r in self.rows if (r["pose"], r["run"], r["after"]) == ("integrated", "104", "confirmed")]
    self.assertEqual(r["prior_mask"], r["final_mask"])
    self.assertEqual((r["added_person"], r["added_type"]), ("86", "side"))
    self.assertAlmostEqual(float(r["added_ms"]), 54.08958)
    self.assertAlmostEqual(float(r["added_speed_kph"]), 17.02679)

  def test_missing_negative_result_rejects_a_false_witness(self):
    from types import SimpleNamespace
    r = SimpleNamespace(cols={"x": np.zeros(11)})
    gt = np.zeros((1, 11))
    with self.assertRaises(ValueError):
      replay.witness(gt, r, r, [(0., .1)])
