"""Check which closed-loop collision labels changed, including new contacts and unnecessary holds."""
from itertools import product
import unittest

from openpilot.tools.corolla_sil.test_moving_replay_evidence import read

CASES = ("z540_0", "z540_135", "z240_145", "z300_145")
PATTERNS = ("both", "double", "larger")
MODES = ("spread", "bin", "near", "two")


class TestCycles(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.rows = read("crossing_inward_cycle")
    cls.data = {(r["scene"], r["pattern"], r["mode"]): r for r in cls.rows}

  def test_grid_and_timing(self):
    self.assertEqual(len(self.rows), 48)
    self.assertEqual(set(self.data), set(product(CASES, PATTERNS, MODES)))
    self.assertEqual({int(r["run"]) for r in self.rows}, set(range(1, 27)))
    for (scene, _, mode), r in self.data.items():
      onset = int(scene.split("_")[1])
      self.assertEqual(r["result"] in ("F", "L"), bool(r["contact_s"]))
      self.assertEqual(bool(r["contact_s"]), float(r["gap_m"]) == 0.)
      self.assertEqual(bool(r["contact_s"]), bool(r["impact_kph"]))
      early = bool(r["new_s"]) and (onset == 0 or float(r["new_s"]) < (onset+3)/10.)
      self.assertEqual(early, bool(int(r["premature"])))
      if mode == "spread":
        self.assertFalse(r["new_s"])
      if r["result"] == "L":
        self.assertAlmostEqual(float(r["contact_s"]), (onset+24)/10.)
        edge = 18.+int(scene[1:].split("_")[0])/100.
        self.assertLessEqual(edge, float(r["end_m"]))
        self.assertLessEqual(float(r["end_m"]), edge+5.23)

  def test_previous_and_frozen_predictions(self):
    station = {r["scene"]: r for r in read("crossing_station") if r["plant"] == "nominal" and r["delay"] == "2" and r["mode"] == "spread"}
    for case, pattern in product(CASES, PATTERNS):
      trial = self.data[case, pattern, "spread"]
      for k in ("result", "contact_s", "impact_kph", "end_m", "decel", "stop2_s", "stop2_m", "go2_s"):
        self.assertEqual(trial[k], station[case][k])
      self.assertEqual(trial["gap_m"], station[case]["gap2_m"])
    checks = 0
    for r in read("crossing_inward_noise_examples"):
      if r["scene"] in CASES and r["error"] == "both":
        trial = self.data[r["scene"], "both", r["method"]]
        self.assertEqual(trial["new_s"], r["use_s"])
        self.assertEqual(trial["premature"], r["false_use"])
        checks += 1
    self.assertEqual(checks, 9)

  def test_negative_control_and_late_contact(self):
    for mode, expected in (("spread", ("PFPP",)*3), ("bin", ("PFPP", "PSPL", "PSPL")),
                           ("near", ("SSSS", "PSSS", "SSSS")), ("two", ("PSLL", "PSPL", "SSSS"))):
      for pattern, row in zip(PATTERNS, expected, strict=True):
        self.assertEqual("".join(self.data[s, pattern, mode]["result"] for s in CASES), row)
    for case in CASES:
      for pattern in PATTERNS:
        self.assertEqual(self.data[case, pattern, "near"]["premature"], "1")
        self.assertEqual(self.data[case, pattern, "two"]["premature"], str(int(pattern == "larger")))
    self.assertGreater(float(self.data["z300_145", "double", "two"]["impact_kph"]), 20.)


if __name__ == "__main__":
  unittest.main()
