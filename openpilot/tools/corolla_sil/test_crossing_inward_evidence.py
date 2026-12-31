"""Independent relational checks over the released desktop outcomes, without simulator imports."""
from collections import Counter
from itertools import product
import unittest

from openpilot.tools.corolla_sil import crossing_inward_plot as plot
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read, ROOT

PLANTS = ("nominal", "slow")
LAGS = ("2", "5")
MODES = ("spread", "zone", "pulse", "guard")
GRID = tuple(f"z{z}_{n}" for z in (240, 300, 540, 720, 900) for n in (0, 115, 125, 135, 145))
PREVIOUS = GRID+("edge", "return", "flash", "echo", "low", "lost", "blank", "late", "plus", "minus")
FAST = ("run24", "run54", "right54", "run90")
EXTRA = FAST+("freeze", "reverse", "twitch", "jump", "silence", "substitute")
STILL = ("edge", "return", "flash", "echo", "freeze", "reverse", "twitch", "jump")


def key(r):
  return r["plant"], r["delay"], r["scene"], r["mode"]


class TestInwardOutcomes(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.rows = read("crossing_inward")
    cls.lookup = {key(r): r for r in cls.rows}

  def test_coverage(self):
    expected = set(product(PLANTS, LAGS, PREVIOUS+EXTRA, MODES))
    self.assertEqual(len(self.rows), 720)
    self.assertEqual(set(self.lookup), expected)
    for plant, delay in product(PLANTS, LAGS):
      trials = {int(r["run"]) for r in self.rows if (r["plant"], r["delay"]) == (plant, delay)}
      self.assertEqual(trials, set(range(1, max(trials)+1)))

  def test_previous(self):
    pairs = [(r, self.lookup[key(r)]) for r in read("crossing_station") if r["mode"] == "spread"]
    self.assertEqual(len(pairs), 140)
    for old, row in pairs:
      for k in ("result", "probe_s", "decel", "stop2_s", "go2_s", "tail_s", "contact_s", "impact_kph", "end_m"):
        self.assertEqual(old[k], row[k])
      self.assertEqual(row["gap_m"], old["gap2_m"])
      self.assertEqual(row["use_s"], old["next_s"])
      self.assertFalse(row["new_s"] or int(row["extra"]))

  def test_clear_and_released(self):
    for row in self.rows:
      role = row["scene"]
      if role in STILL or role.endswith("_0"):
        self.assertFalse(row["contact_s"])
      if row["mode"] == "guard" and role == "reverse":
        self.assertTrue(row["outward_s"])
      if row["mode"] == "spread" and role in GRID and role.endswith("_0"):
        self.assertEqual(row["result"], "P")

  def test_causal_observations(self):
    for r in self.rows:
      end = float(r["contact_s"] or 25)
      for k in ("use_s", "new_s", "motion_s", "outward_s", "probe_s", "stop2_s", "go2_s", "tail_s"):
        if r[k]:
          self.assertLessEqual(float(r[k]), end)
      self.assertEqual(bool(r["new_s"]), bool(int(r["extra"])))
      if r["new_s"]:
        self.assertGreater(float(r["line_m"]), 18.60)
        self.assertGreaterEqual(float(r["kph"]), 0.)
        self.assertLessEqual(float(r["use_s"]), float(r["new_s"]))
        if r["mode"] != "zone":
          self.assertLessEqual(float(r["motion_s"]), float(r["new_s"]))
      else:
        self.assertFalse(r["line_m"] or r["kph"] or r["remaining_m"])
      if r["go2_s"]:
        self.assertGreater(float(r["go2_s"]), float(r["stop2_s"]))

  def test_contact_geometry(self):
    for r in self.rows:
      name = r["scene"]
      if name in GRID:
        offset, stamp = map(int, name[1:].split("_"))
        entry = stamp/10.+2.4 if stamp else None
      elif name in FAST:
        offset = int(name[-2:])*10
        entry = (13.5 if offset == 540 else 14.5)+1.2
      else:
        offset, entry = 540, 13.9
      edge = 18.+offset/100.
      if r["new_s"]:
        self.assertGreaterEqual(float(r["remaining_m"])+float(r["line_m"])-edge, -1e-5)
        self.assertLessEqual(edge-float(r["remaining_m"]), float(r["end_m"])+1e-5)
      self.assertEqual(r["result"] in ("L", "F"), bool(r["contact_s"]))
      self.assertEqual(bool(r["contact_s"]), bool(r["impact_kph"]))
      self.assertEqual(r["result"] == "P", bool(r["tail_s"]))
      if r["contact_s"]:
        if entry is None:
          self.fail(f"Unexpected contact in the stationary control {name}")
        self.assertGreaterEqual(float(r["contact_s"]), entry-1e-5)
        self.assertEqual(float(r["gap_m"]), 0.)
        if r["result"] == "L":
          self.assertAlmostEqual(float(r["contact_s"]), entry, places=4)
          self.assertTrue(edge-1e-5 <= float(r["end_m"]) <= edge+5.23001)
        if r["result"] == "F":
          self.assertAlmostEqual(float(r["end_m"]), edge, places=4)
      elif r["result"] == "P":
        self.assertGreater(float(r["end_m"]), edge+5.23)
      else:
        self.assertLessEqual(float(r["end_m"]), edge+5.23)

  def test_mismatched_occupant(self):
    for plant, delay, mode in product(PLANTS, LAGS, MODES):
      a = self.lookup[plant, delay, "reverse", mode]
      b = self.lookup[plant, delay, "substitute", mode]
      self.assertEqual(a["run"], b["run"])
      self.assertFalse(a["contact_s"])
      if a["result"] == "P":
        self.assertTrue(b["contact_s"])

  def test_figure(self):
    self.assertEqual(plot.graphic(self.rows), (ROOT/"crossing_inward.svg").read_text())
    with self.assertRaises(ValueError):
      plot.graphic(self.rows+self.rows[:1])

  def test_ideal_notice_clocks(self):
    ideal = [r for r in read("crossing_notice") if r["arm"] == "delivered"]
    self.assertEqual(len(ideal), 13)
    for example in ideal:
      group = example["plant"], example["delay"], example["scene"]
      old = self.lookup[*group, "spread"]
      self.assertEqual(old["result"], example["prior"])
      self.assertEqual(old["impact_kph"], example["spread_impact_kph"])
      self.assertEqual(old["probe_s"], example["probe_s"])
      self.assertEqual(old["use_s"], example["spread_select_s"])
      for mode in ("pulse", "guard"):
        row = self.lookup[*group, mode]
        if row["new_s"]:
          self.assertGreaterEqual(float(row["new_s"]), float(example["select_s"]))
          self.assertAlmostEqual(float(row["line_m"]), float(example["edge_m"]))
          if row["new_s"] == example["select_s"] and mode == "guard":
            for field in ("result", "contact_s", "impact_kph", "end_m"):
              self.assertEqual(row[field], example[field])

  def test_unchanged_late_approach_has_no_new_input(self):
    for plant, delay, scene in product(PLANTS, LAGS, GRID):
      onset = int(scene.split("_")[1])
      for mode in ("pulse", "guard"):
        row = self.lookup[plant, delay, scene, mode]
        if row["motion_s"]:
          self.assertNotEqual(onset, 0)
          self.assertGreaterEqual(float(row["motion_s"]), (onset+1+int(delay))/10.)
        if not row["new_s"]:
          before = self.lookup[plant, delay, scene, "spread"]
          for field in ("result", "contact_s", "impact_kph", "end_m", "gap_m", "decel"):
            self.assertEqual(row[field], before[field])

  def test_pair_history_before_first_possible_receipt(self):
    counts = Counter()
    for plant, delay, mode, prefix in product(PLANTS, LAGS, MODES, ("z240", "z300", "z540", "z720", "z900")):
      waiting = self.lookup[plant, delay, prefix+"_0", mode]
      for t in (115, 125, 135, 145):
        moving = self.lookup[plant, delay, f"{prefix}_{t}", mode]
        earliest = (t+int(delay)+1)/10.
        for r in (waiting, moving):
          if r["new_s"] and float(r["new_s"]) < earliest:
            self.assertEqual(r["new_s"], waiting["new_s"])
            self.assertEqual(r["new_s"], moving["new_s"])
            self.assertEqual(r["line_m"], moving["line_m"])
            self.assertEqual(r["line_m"], waiting["line_m"])
            self.assertEqual(mode, "zone")
        counts[mode, moving["result"]] += 1
    self.assertEqual({k: v for (mode, k), v in counts.items() if mode == "spread"}, {"L": 11, "F": 14, "P": 2, "S": 53})

  def test_trade_offs_by_group(self):
    self.assertEqual(len({(r["plant"], r["delay"], r["run"]) for r in self.rows}), 362)
    counts = {}
    for mode in MODES:
      group = [r for r in self.rows if r["mode"] == mode]
      main = [r for r in group if r["scene"] in GRID and not r["scene"].endswith("_0")]
      before = [self.lookup[*key(r)[:-1], "spread"] for r in main]
      self.assertEqual(len(main), 80)
      fast = [r for r in group if r["scene"] in FAST]
      self.assertEqual(len(fast), 16)
      bad = [r for r in group if r["scene"] not in GRID+STILL+FAST]
      self.assertEqual(len(bad), 32)
      counts[mode] = (sum(r["result"] == "F" for r in main), sum(r["result"] == "L" for r in main),
                      sum(bool(b["contact_s"]) and not a["contact_s"] for a, b in zip(before, main, strict=True)),
                      sum(bool(a["contact_s"]) and not b["contact_s"] for a, b in zip(before, main, strict=True)),
                      sum(bool(r["contact_s"]) for r in fast), sum(bool(r["contact_s"]) for r in bad),
                      sum(r["result"] == "S" for r in group if r["scene"] in STILL or r["scene"].endswith("_0")))
    self.assertEqual(counts, {"spread": (14, 11, 0, 0, 5, 19, 6), "zone": (0, 0, 0, 25, 0, 15, 52),
                              "pulse": (0, 4, 2, 23, 2, 19, 6), "guard": (0, 4, 2, 23, 2, 8, 18)})

  def test_guard_failure_modes(self):
    for plant, delay in product(PLANTS, LAGS):
      for role in ("twitch", "jump"):
        keep = self.lookup[plant, delay, role, "guard"]
        self.assertTrue(keep["stop2_s"])
        self.assertEqual(keep["result"], "S")
        self.assertEqual(self.lookup[plant, delay, role, "pulse"]["result"], "P")
      for role in ("low", "substitute"):
        self.assertEqual(self.lookup[plant, delay, role, "guard"]["result"], "F")
      for role in ("lost", "blank", "silence"):
        self.assertEqual(self.lookup[plant, delay, role, "guard"]["result"], "S")
      self.assertEqual(self.lookup[plant, delay, "reverse", "guard"]["result"], "P")
    for role in ("z240_145", "z300_145"):
      for mode in ("pulse", "guard"):
        b = self.lookup["nominal", "2", role, mode]
        self.assertEqual(b["result"], "L")
        self.assertEqual(float(b["contact_s"]), 16.9)
        self.assertGreater(float(b["impact_kph"]), 4.5)
    self.assertAlmostEqual(float(self.lookup["slow", "2", "z240_145", "guard"]["gap_m"]), .00757)


if __name__ == "__main__":
  unittest.main()
