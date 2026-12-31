"""Check which original target-lane tracks generated a measured alert or a later small gap.

Post-replay audit only. No track identifiers or scoring data flow to the simulated driver.
"""
import argparse
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import ngsim, traffic
from openpilot.tools.corolla_sil.road_eval import write

TICKS = {36: (8, 9, 29), 79: (-1, 2, 5, 6, 9), 82: (-1, 2, 5, 6, 9)}


def neighbors(data: np.ndarray, ego: int, others: np.ndarray, target: int) -> list[dict]:
  """Report the two smallest gaps, counting warnings across the entire target lane."""
  measured = []
  for j in others:
    if data[j, 0] == data[ego, 0] or data[j, 13] != target:
      continue
    d = float((data[j, 5] - data[ego, 5]) * traffic.FT)
    length = float(data[j, 8] * traffic.FT)
    measured.append({"other": int(data[j, 0]), "front_m": d, "length_m": length, "gap_m": traffic.gap(d, length),
                     "measured": traffic.warning(d, length)})
  count = sum(r["measured"] for r in measured)
  measured.sort(key=lambda r: (r["gap_m"], r["other"]))
  return [{"rank": k, "warnings": count, **r} for k, r in enumerate(measured[:2], 1)]


def audit(data: np.ndarray) -> list[dict]:
  order = np.argsort(data[:, 1], kind="stable")
  frames = data[order, 1].astype(int)
  offsets = np.searchsorted(frames, np.arange(frames[-1] + 2))
  events = traffic.events(data)
  result = []
  for number, ticks in TICKS.items():
    event = events[number - 1]
    for tick in ticks:
      ego = event.anchor - 20 + tick
      frame = int(data[ego, 1])
      others = order[offsets[frame]:offsets[frame + 1]]
      for details in neighbors(data, ego, others, event.target):
        result.append({"case": number, "tick_s": tick / 10., "frame": frame, "target": event.target, **details})
  return result


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("path", type=Path)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  write(args.csv, audit(ngsim.load(args.path)))


if __name__ == "__main__":
  main()
