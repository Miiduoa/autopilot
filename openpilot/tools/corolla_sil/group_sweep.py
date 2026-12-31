"""Fixed-position association sensitivity. No simulated acceleration or vehicle commands."""
import argparse
import csv
from dataclasses import replace
from itertools import product
from pathlib import Path

from openpilot.tools.corolla_sil.group_yield import METHODS, GroupGate, RangeCamera, trials
from openpilot.tools.corolla_sil.yielding import FRAME

CASES = {s.name: s for s in trials() if s.name in ("swap_33", "parallel_swap")}
X_CM = (0, 25, 32, 33, 40, 50)
Y_CM = (-20, 0, 20)
GAPS = range(FRAME, 1301, FRAME)  # last detection to first replacement, inclusive of a normal frame
END = 10000


def visible_pair(case: str, x_cm: int, y_cm: int, gap: int) -> tuple[RangeCamera, RangeCamera]:
  a, b = CASES[case].cameras
  early, late = (a, b) if case == "parallel_swap" else (b, a)
  assert isinstance(early, RangeCamera) and isinstance(late, RangeCamera)
  sign = -1 if early is a else 1
  last = early.blackout[0] - FRAME
  return (replace(early, bias_x=sign * x_cm / 100.),
          replace(late, bias_x=-sign * x_cm / 100., bias_y=y_cm / 100., blackout=(0, last + gap)))


def released(case: str, x_cm: int, y_cm: int, gap: int, method: str) -> bool:
  pair = visible_pair(case, x_cm, y_cm, gap)
  gate = GroupGate(method)
  # The first track disappears while a hold is active. Its owner stops
  # in the lane. Only the other, departing pedestrian is subsequently seen.
  held = []
  for ms in range(0, END - pair[0].delay_ms + FRAME, FRAME):
    obs = tuple(r for camera in pair if (r := camera.sample(ms, 33.)) is not None)
    holds = gate.update(ms, obs, 33., 0.)
    if ms >= pair[0].blackout[0] - FRAME:
      held.append(bool(holds))
  if not held[0]:
    raise RuntimeError("Expected a hold before the observation was lost")
  return not all(held)


def rows():
  for case, x, y, method in product(CASES, X_CM, Y_CM, METHODS):
    gaps = [g for g in GAPS if released(case, x, y, g, method)]
    yield {"case": case, "x_cm": x, "new_y_cm": y, "method": method,
           "tested": len(GAPS), "released": len(gaps), "released_gaps_ms": "|".join(map(str, gaps))}


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  with args.csv.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["case", "x_cm", "new_y_cm", "method", "tested", "released", "released_gaps_ms"], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows())


if __name__ == "__main__":
  main()
