"""Cross-check the public tables independently of the SIL build."""
from collections import Counter
from itertools import product
import unittest

from openpilot.tools.corolla_sil import crossing_station_plot as plot
from openpilot.tools.corolla_sil.test_moving_replay_evidence import ROOT, read

PLANTS = ("nominal", "slow")
DELAYS = ("2", "5")
STARTS = (0, 115, 125, 135, 145)
Z = (240, 300, 540, 720, 900)
MAIN = tuple(f"z{z}_{t}" for z in Z for t in STARTS)
HAZARDS = tuple(name for name in MAIN if not name.endswith("_0"))
CONTROLS = ("edge", "return", "flash", "echo")
FAULTS = ("low", "lost", "blank", "late", "plus", "minus")
MODES = ("fixed", "optical", "retain", "spread", "memory")


def key(row):
  return row["plant"], row["delay"], row["scene"], row["mode"]


class TestStationEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.data = read("crossing_station")
    cls.twins = read("crossing_station_twins")
    cls.path = read("crossing_station_path")
    cls.records = {key(row): row for row in cls.data}

  def test_complete(self):
    self.assertEqual(len(self.data), 700)
    expected = set(product(PLANTS, DELAYS, MAIN+CONTROLS+FAULTS, MODES))
    self.assertEqual(set(self.records), expected)
    for plant, delay in product(PLANTS, DELAYS):
      ids = {int(r["run"]) for r in self.data if (r["plant"], r["delay"]) == (plant, delay)}
      self.assertEqual(ids, set(range(1, max(ids)+1)))

  def test_admissible_and_observed(self):
    for row in self.data:
      end = float(row["contact_s"] or 25)
      for tag in ("cam_s", "probe_s", "last18_s", "next_s", "last_s", "stop2_s", "go2_s", "tail_s"):
        if row[tag]:
          self.assertLessEqual(float(row[tag]), end)
      if row["next_s"]:
        self.assertNotEqual(row["mode"], "fixed")
        observed = ("cam_s", "probe_s") if row["mode"] in ("spread", "memory") else ("cam_s",)
        self.assertLessEqual(min(float(row[k]) for k in observed if row[k]), float(row["next_s"]))
        self.assertGreater(float(row["next_m"]), 18.6)
        self.assertLessEqual(float(row["next_s"]), float(row["last_s"]))
      else:
        self.assertFalse(row["next_m"] or row["last_s"])
      if row["go2_s"]:
        self.assertLess(float(row["stop2_s"]), float(row["go2_s"]))

  def test_first_contact_before_terminal_credit(self):
    for r in self.data:
      code, name = r["result"], r["scene"]
      self.assertIn(code, ("F", "L", "S", "P", "U"))
      self.assertEqual(code in ("F", "L"), bool(r["contact_s"]))
      self.assertEqual(code == "P", bool(r["tail_s"]))
      if code == "S":
        self.assertEqual(float(r["end_kph"]), 0.)
      if name in CONTROLS or name.endswith("_0"):
        self.assertFalse(r["contact_s"])
      if r["contact_s"]:
        t = float(r["contact_s"])
        self.assertEqual(r["end_kph"], r["impact_kph"])
        self.assertEqual(float(r["gap2_m"]), 0.)
        z, start = map(int, name[1:].split("_")) if name in MAIN else (540, 115)
        self.assertGreaterEqual(t, start/10.+2.4-1e-5)
        if code == "F":
          self.assertAlmostEqual(float(r["end_m"]), 18.+z/100., places=4)
        else:
          self.assertAlmostEqual(t, start/10.+2.4, places=4)

  def test_legacy_positions(self):
    count = 0
    for source in ("crossing_corridor", "crossing_corridor_depth"):
      for prev in read(source):
        if prev["mode"] == "strip" and prev["rule"] == "margin" and prev["scene"] in MAIN:
          p, lag, name, _ = key(prev)
          item = self.records[p, lag, name, "fixed"]
          if prev["result"] == "U":
            self.assertGreater(float(item["contact_s"]), 20.)
          else:
            for field in ("result", "contact_s", "impact_kph", "tail_s"):
              self.assertEqual(item[field], prev[field])
          count += 1
    self.assertEqual(count, 52)

  def test_optical_vs_ideal(self):
    prior = read("crossing_tail_follow_front")
    for item in prior:
      mode = "fixed" if item["arm"] == "original" else "optical"
      row = self.records["nominal", "5", "z540_115", mode]
      for old, new in (("stop_s", "stop2_s"), ("stop_m", "stop2_m"), ("restart_s", "go2_s"), ("last_line_s", "last18_s"),
                       ("add_s", "next_s"), ("until_s", "last_s"), ("end_m", "end_m"), ("contact_s", "contact_s"), ("impact_kph", "impact_kph")):
        self.assertEqual(item[old], row[new])
    self.assertEqual(self.records["nominal", "5", "z540_115", "optical"]["gap2_m"], "4.7456")

  def test_curve(self):
    segments = [[r for r in self.path if r["mode"] == mode] for mode in ("fixed", "optical")]
    self.assertEqual(list(map(len, segments)), [65, 111])
    self.assertEqual([float(r["t_s"]) for r in segments[1]], [i/10. for i in range(140, 251)])
    self.assertEqual([float(r["t_s"]) for r in segments[0]], [i/10. for i in range(140, 204)]+[20.39646])
    for i in range(18):
      for k in ("speed_kph", "front_m", "t_s"):
        self.assertEqual(segments[0][i][k], segments[1][i][k])
    self.assertTrue(all(r["line_m"] == "23.4" for r in segments[1][17:]))
    self.assertTrue(all(not r["line_m"] for r in segments[0][17:]))
    self.assertTrue(all(float(r["speed_kph"]) == 0. for r in segments[1] if float(r["t_s"]) >= 16.8))

  def test_pairing(self):
    expected = set(product(PLANTS, DELAYS, ("flash", "echo"), ("fixed", "spread", "memory", "confirmed"), ("clear", "hidden")))
    self.assertEqual(len(self.twins), len(expected))
    for row in self.twins:
      p, d, scene, mode = key(row)
      expected.remove((*key(row), row["truth"]))
      if mode == "confirmed":
        mode = "memory" if scene == "echo" else "spread"
      same = self.records[p, d, scene, mode]
      self.assertEqual(row["run"], same["run"])
      self.assertEqual(row["next_s"], same["next_s"])
      if row["truth"] == "clear":
        for k in ("result", "decel", "end_m", "stop2_s", "go2_s", "stop2_m", "contact_s"):
          self.assertEqual(row[k], same[k])
      elif row["contact_s"]:
        self.assertEqual(row["result"], "F")
        self.assertEqual(float(row["end_m"]), 23.4)
    self.assertFalse(expected)

  def test_render(self):
    self.assertEqual((ROOT/"crossing_station.svg").read_text(), plot.graphic(self.data, self.path))
    with self.assertRaises(ValueError):
      plot.graphic([self.data[0], *self.data], self.path)

  def test_paired_outcomes(self):
    self.assertEqual(len({(r["plant"], r["delay"], r["run"]) for r in self.data}), 191)
    for mode, frontal in zip(MODES, (57, 41, 36, 14, 14), strict=True):
      pairs = [(self.records[p, d, n, "fixed"], self.records[p, d, n, mode]) for p, d, n in product(PLANTS, DELAYS, HAZARDS)]
      self.assertEqual(Counter((a["result"], b["result"]) for a, b in pairs),
                       Counter({("F", "F"): frontal, ("F", "S"): 57-frontal, ("L", "L"): 11, ("P", "P"): 2, ("S", "S"): 10}))
      controls = [r for r in self.data if r["scene"].endswith("_0") and r["mode"] == mode]
      self.assertEqual(Counter(r["result"] for r in controls), {"P": 20})

  def test_falsely_clear_and_missing(self):
    for mode, counts in zip(MODES, ((4, 3, 2, 2, 2, 2), (4, 3, 2, 2, 0, 0), (4, 3, 0, 0, 0, 0),
                                   (4, 3, 4, 0, 0, 0), (4, 3, 0, 0, 0, 0)), strict=True):
      for scene, n in zip(FAULTS, counts, strict=True):
        group = [r for r in self.data if (r["scene"], r["mode"]) == (scene, mode)]
        self.assertEqual(sum(r["result"] == "F" for r in group), n)
    for d in DELAYS:
      self.assertEqual(self.records["slow", d, "blank", "fixed"]["result"], "S")
      self.assertGreater(float(self.records["slow", d, "blank", "spread"]["impact_kph"]), 19.)
    self.assertEqual(self.records["slow", "5", "z240_125", "retain"]["gap2_m"], "0.01058")

  def test_cost_of_memory(self):
    for mode, expected in zip(MODES, (2, 2, 8, 6, 16), strict=True):
      count = sum(r["result"] == "S" for r in self.data if r["scene"] in CONTROLS and r["mode"] == mode)
      self.assertEqual(count, expected)
    for mode in ("spread", "memory", "confirmed"):
      for scene in ("flash", "echo"):
        keep = mode == "memory" or (mode == "confirmed" and scene == "echo")
        sample = [r for r in self.twins if (r["mode"], r["scene"]) == (mode, scene)]
        self.assertEqual(sum(r["result"] == "F" and r["truth"] == "hidden" for r in sample), 0 if keep else 3)
        self.assertEqual(sum(r["result"] == "S" and r["truth"] == "clear" for r in sample), 4 if keep else 1)


if __name__ == "__main__":
  unittest.main()
