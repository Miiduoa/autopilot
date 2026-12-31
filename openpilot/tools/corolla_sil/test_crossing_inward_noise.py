"""Offline sensitivity and measurement checks; no simulator input files are required."""
import unittest

from openpilot.tools.corolla_sil import crossing_inward as p, crossing_inward_cycle as cycle, crossing_inward_noise as n
from openpilot.tools.corolla_sil import crossing_inward_sil as sim
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


def event(x, line):
  return p.Reading(sim.EMPTY.original, (p.Patch(-1, line, x),))


class TestNoise(unittest.TestCase):
  def test_error_phase(self):
    self.assertEqual([cycle.offsets("both", i) for i in range(4)], [(.06, .06), (-.06, -.06)]*2)
    self.assertEqual([cycle.offsets("double", i) for i in range(4)], [(.06, .06)]*2+[(-.06, -.06)]*2)
    self.assertEqual(cycle.offsets("larger", 2), (-.12, -.06))
    with self.assertRaises(ValueError):
      cycle.offsets("missing", 0)

  def test_centimetre_straddle(self):
    near, far = [p.positions([4.1]*3, [23.4+d]*3)[0] for d in (-.01, .01)]
    self.assertEqual(near.line, 23.3)
    self.assertEqual(far.line, 23.4)
    for method in n.MATCH:
      gate = cycle.Instant(method)
      for i in range(7):
        got = gate.step(event(4.5-.15*i, 23.4 if i % 2 else 23.3))
        self.assertEqual(bool(got), (method == "near" and i >= 1) or (method == "two" and i >= 2))

  def test_instant_does_not_keep_earlier_position(self):
    for method in n.MATCH:
      gate = cycle.Instant(method)
      for x in (4.5, 4.35, 4.2):
        last = gate.step(event(x, 23.4))
      self.assertEqual(last, (23.4,))
      self.assertEqual(gate.step(sim.EMPTY), ())

  def test_aliasing(self):
    for pattern, active in (("both", False), ("double", False), ("larger", True)):
      gate = cycle.Instant("two")
      records = []
      for i in range(12):
        x, z = cycle.offsets(pattern, i)
        records.append(gate.step(event(4.5+x, 23.4 if z > 0. else 23.3)))
      self.assertEqual(any(records), active)

  def test_geometry_independent_of_observer(self):
    for name in ("z240_145", "z540_0", "z900_145"):
      src = sim.Sensor(name, {}, {})
      for tick in (1, 125, 145, 155, 168):
        for travel in (15.31, 18., 20.1):
          x, z = n.rays(src.raw.surface[tick], travel)
          self.assertEqual(p.positions(x, z), src.capture(tick, travel).patches)

  def test_frozen_summary(self):
    rows = read("crossing_inward_noise")
    records = {(r["error"], r["method"]): r for r in rows}
    self.assertEqual(len(rows), 18)
    for error in n.ERRORS:
      for method in n.MATCH:
        r = records[error, method]
        self.assertEqual(sum(int(r[k]) for k in ("early_use", "prompt", "later", "none")), 80)
        self.assertEqual(int(r["waiting"]), 20)
    self.assertEqual(int(records["clean", "bin"]["prompt"]), 58)
    for err in ("cm", "depth", "both"):
      self.assertEqual(int(records[err, "bin"]["none"]), 80)
      self.assertEqual(int(records[err, "two"]["prompt"]), 58)
    for err in ("lateral", "both"):
      self.assertEqual(int(records[err, "near"]["false_use"]), 20)
      self.assertEqual(int(records[err, "two"]["false_use"]), 0)

  def test_frozen_onset_and_timing(self):
    rows = read("crossing_inward_noise_examples")
    self.assertEqual(len(rows), 72)
    self.assertEqual(len({(r["scene"], r["error"], r["method"]) for r in rows}), 72)
    for r in rows:
      onset = int(r["scene"].split("_")[1])
      self.assertEqual(r["earliest_s"], str((onset+3)/10.) if onset else "")
      if r["use_s"]:
        self.assertLessEqual(float(r["motion_s"]), float(r["use_s"]))
        self.assertEqual(bool(int(r["false_use"])), not onset or float(r["use_s"]) < (onset+3)/10.)
      else:
        self.assertFalse(r["offset_m"] or int(r["false_use"]) or int(r["prompt"]))


if __name__ == "__main__":
  unittest.main()
