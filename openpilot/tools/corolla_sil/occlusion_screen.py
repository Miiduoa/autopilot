"""Synthetic fixed-speed observation check on seeds outside the closed-loop comparisons.

Count track flags only. No planner, braking or CAN simulation is run here.
"""
import csv
import math
import sys

from openpilot.tools.corolla_sil.crossing import RADIUS
from openpilot.tools.corolla_sil.occlusion import DELAYS, FRAME_MS, METHODS, Scene, Stream, scenes
from openpilot.tools.corolla_sil.plant import ACCEL_MIN

SCREEN_SEEDS = range(200, 300)


def screen(scene: Scene, delay_ms: int, method: str) -> dict:
  p = scene.person
  v = p.kph / 3.6
  # An optimistic comparison point only: instantaneous constant deceleration
  # at the nominal command limit. This ignores actual delay, gain and jerk.
  stopping_distance = v ** 2 / (2 * -ACCEL_MIN)
  end_ms = 1000 * (p.gap - RADIUS) / v
  samples = []
  for ms in range(0, math.ceil(end_ms), FRAME_MS):
    t = ms / 1000.
    gap = p.gap - v * t
    obs = (p.gap, p.y(t)) if scene.visible(t, gap) and p.visible(t) else None
    samples.append((ms, gap, obs))
  ever = early = toggles = 0
  active_ms = 0.
  first_flags = []
  for seed in SCREEN_SEEDS:
    stream = Stream(delay_ms, method, seed)
    previous = flagged = False
    for ms, gap, obs in samples:
      current = stream.update(ms, obs) is not None
      if current and not flagged:
        flagged = True
        ever += 1
        early += gap - RADIUS >= stopping_distance
        first_flags.append(ms)
      toggles += current != previous
      if current:
        active_ms += min(FRAME_MS, end_ms - ms)
      previous = current
  return {"name": p.name, "delay_ms": delay_ms, "method": method, "seeds": len(SCREEN_SEEDS),
          "any_flag": ever, "by_ideal_stop_distance": early, "mean_first_ms_if_flagged": round(sum(first_flags) / ever, 2) if ever else None,
          "mean_toggles": toggles / len(SCREEN_SEEDS), "mean_active_ms": round(active_ms / len(SCREEN_SEEDS), 2)}


def main() -> None:
  rows = [screen(scene, delay, method) for scene in scenes().values() for delay in DELAYS for method in METHODS]
  writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
  writer.writeheader()
  writer.writerows(rows)


if __name__ == "__main__":
  main()
