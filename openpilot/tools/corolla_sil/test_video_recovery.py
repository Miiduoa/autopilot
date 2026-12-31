"""Synthetic checks for the deliberately narrow short-gap refit experiment."""
import unittest

from openpilot.tools.corolla_sil.group_yield import METHODS, GroupGate
from openpilot.tools.corolla_sil.yielding import FRAME, Reading


def sample(ms: int, *, dx: float = 0., dy: float = 0.) -> Reading:
  return Reading(ms, 37.2 + dx, (ms / 1000. - 5.75) * 1.2 + dy, 1.2)


def gap_result(dt: int, *, dx: float = 0., dy: float = 0.) -> float | None:
  gate = GroupGate("refit")
  for ms in range(0, 2050, FRAME):
    gate.update(ms, (sample(ms),), 33., 0.)
  for ms in range(2050, 2000 + dt, FRAME):
    gate.update(ms, (), 33., 0.)
  gate.update(2000 + dt, (sample(2000 + dt, dx=dx, dy=dy),), 33., 0.)
  return gate.tracks[0].vy


def timeline(method: str, missing: set[int]) -> tuple[int, int]:
  gate = GroupGate(method)
  peak = 0
  held = []
  for ms in range(0, 8000, FRAME):
    held = gate.update(ms, () if ms in missing else (sample(ms),), 33., 0.)
    peak = max(peak, len(held))
  return peak, len(held)


class TestRecovery(unittest.TestCase):
  def test_only_consistent_short_gaps_are_refit(self):
    for dt in (100, 150):
      estimate = gap_result(dt)
      assert estimate is not None
      self.assertAlmostEqual(estimate, 1.2)
    self.assertIsNone(gap_result(200))
    self.assertIsNone(gap_result(100, dx=.051))
    self.assertIsNone(gap_result(100, dy=.03))

  def test_no_new_implicit_baseline_or_unobserved_release(self):
    self.assertEqual(METHODS, ("nearest", "tracks", "projected"))
    for method in ("projected", "refit"):
      self.assertEqual(timeline(method, set(range(3000, 8000, FRAME))), (1, 1))
      self.assertEqual(timeline(method, set(range(850, 1200, FRAME))), (1, 0))

  def test_repeated_dropouts(self):
    missing = {2850, 2900, 2950, 3100, 3200, 3650, 4000}
    self.assertEqual(timeline("projected", missing), (2, 1))
    self.assertEqual(timeline("refit", missing), (1, 0))
