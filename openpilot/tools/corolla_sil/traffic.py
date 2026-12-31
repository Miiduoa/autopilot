"""Observe the Corolla lane-change request in recorded traffic. No path generation or lane actuation."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import ngsim
from openpilot.tools.corolla_sil.lane_intent import Intent, replay

FT = .3048
LENGTH = 4.63  # virtual Corolla, metres
POLICIES = ("absent", "delayed", "current", "projected")


@dataclass(frozen=True)
class Event:
  kind: str
  anchor: int  # first new lane frame, or matched time origin in a constant-lane track
  lane: int  # lane occupied before the anchor
  target: int


def covered(track: np.ndarray, i: int) -> bool:
  # Keep the full input history and outcome window away from both ends of camera coverage.
  y = track[i - 28:i + 6, 5] * FT
  return bool(np.all((y >= 90.) & (y <= 530.)))


def events(data: np.ndarray) -> list[Event]:
  """Use actual completed changes and separate constant-lane what-ifs. No synthesized steering."""
  selected = []
  starts = np.r_[0, np.flatnonzero(np.diff(data[:, 0])) + 1]
  for track_start, track_end in zip(starts, np.r_[starts[1:], len(data)], strict=True):
    a = data[track_start:track_end]
    if a[0, 10] != 2 or len(a) < 60:
      continue
    lanes = a[:, 13].astype(int)

    changes = np.flatnonzero(np.diff(lanes)) + 1
    for index in changes:
      before, after = int(lanes[index - 1]), int(lanes[index])
      if max(before, after) > 5 or abs(after - before) != 1 or index < 30 or index + 30 > len(a):
        continue
      if np.all(lanes[index - 30:index] == before) and np.all(lanes[index:index + 30] == after) and covered(a, int(index)):
        selected.append(Event("change", int(track_start + index), before, after))

    # The data only contain actions people actually took. Also examine both sides
    # of a deterministic subsample that stayed in one interior lane throughout.
    if not len(changes) and lanes[0] in (2, 3, 4) and int(a[0, 0]) % 10 == 0:
      for index in range(30, len(a) - 29):
        if a[index, 5] * FT >= 250. and covered(a, int(index)):
          lane = int(lanes[0])
          for other in (lane - 1, lane + 1):
            selected.append(Event("steady", int(track_start + index), lane, other))
          break
  return selected


def warning(front: float, length: float, relative_speed: float = 0.) -> bool:
  """Hypothetical longitudinal corridor, 4 m behind our rear to 2 m ahead of our front.

  The optionally projected other vehicle remains in the target lane and sweeps
  an interval over two seconds. front is relative to the ego's front bumper.
  """
  end = front + relative_speed * 2.
  eps = 1e-9  # Include exact decimal boundaries despite binary roundoff.
  return min(front, end) - length <= 2. + eps and max(front, end) >= -LENGTH - 4. - eps


def gap(front: float, length: float) -> float:
  """Signed longitudinal bumper gap. Overlap is nonpositive, irrespective of lateral clearance."""
  return max(front - length, -LENGTH - front)


@dataclass(frozen=True)
class Case:
  kind: str
  number: int
  direction: str
  speed: float
  signals: dict[str, tuple[bool, ...]]
  gap_now: float | None
  gap_min: float | None
  closest_s: float | None
  closest_class: int | None


def prepare(data: np.ndarray, order: np.ndarray, offsets: np.ndarray, event: Event, number: int) -> Case:
  """Make synthetic BSM inputs only from current and older positions. Evaluate gaps separately."""
  i = event.anchor
  ego = data[i, 0]

  def neighbors(t: int):
    frame = int(data[i + t, 1])
    idx = order[offsets[frame]:offsets[frame + 1]]
    return idx[(data[idx, 0] != ego) & (data[idx, 13] == event.target)]

  active, projected = {}, {}
  # Relative time here is in 100 ms source frames. Blinker starts at -20,
  # the single simulated acknowledgment at -15, and the final 20 Hz sample at 0.
  for t in range(-23, 1):
    active[t] = projected[t] = False
    for j in neighbors(t):
      d = (data[j, 5] - data[i + t, 5]) * FT
      length = data[j, 8] * FT
      active[t] |= warning(d, length)
      # IDs associate past measurements within the recording. No forward differences.
      speed = 0.
      if j >= 5 and data[j - 5, 0] == data[j, 0]:
        previous = (data[j - 5, 5] - data[i + t - 5, 5]) * FT
        speed = (d - previous) / .5
      projected[t] |= warning(d, length, speed)
  samples = [k // 2 - 20 for k in range(41)]
  signals = {"absent": (False,) * 41, "delayed": tuple(bool(active[t - 3]) for t in samples),
             "current": tuple(bool(active[t]) for t in samples), "projected": tuple(bool(projected[t]) for t in samples)}

  # Scoring only. The target lane is fixed even if either driver changes lanes.
  now = best = at = kind = None
  for t in range(-15, 6):
    for j in neighbors(t):
      separation = gap((data[j, 5] - data[i + t, 5]) * FT, data[j, 8] * FT)
      if t == -15 and (now is None or separation < now):
        now = float(separation)
      if best is None or separation < best:
        best, at, kind = float(separation), (t + 20) / 10., int(data[j, 10])
  return Case(event.kind, number, "left" if event.target < event.lane else "right", float(data[i - 20, 11] * FT), signals, now, best, at, kind)


def trials(data: np.ndarray) -> list[Case]:
  order = np.argsort(data[:, 1], kind="stable")
  frames = data[order, 1].astype(int)
  offsets = np.searchsorted(frames, np.arange(frames[-1] + 2))
  return [prepare(data, order, offsets, event, n) for n, event in enumerate(events(data), 1)]


def run(case: Case) -> list[dict]:
  # Share only identical CAN inputs within the same case, keeping hardware presence distinct.
  seen: dict[tuple[bool, tuple[bool, ...]], Intent] = {}
  results = []
  for policy in POLICIES:
    key = (policy != "absent", case.signals[policy])
    has_bsm, bsm = key
    if key not in seen:
      seen[key] = replay(case.speed, case.direction, bsm, has_bsm=has_bsm)
    outcome = seen[key]
    results.append({"case": case.number, "kind": case.kind, "direction": case.direction, "speed_kph": case.speed * 3.6,
                    "gap_now": case.gap_now, "gap_min": case.gap_min, "closest_s": case.closest_s, "other_class": case.closest_class,
                    "policy": policy, "warning_at_nudge": bsm[10], "request_s": outcome.request_s, "late_warning_s": outcome.late_bsm_s,
                    "persisted": outcome.persisted, "overlap_frames": outcome.overlap_frames})
  return results


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("path", type=Path)
  parser.add_argument("--csv", type=Path, required=True)
  parser.add_argument("--jobs", type=int, default=2)
  args = parser.parse_args()
  cases = trials(ngsim.load(args.path))
  print(f"{len(cases)} events, {sum(c.kind == 'change' for c in cases)} completed changes", flush=True)
  with ProcessPoolExecutor(args.jobs) as pool, args.csv.open("w", newline="") as f:
    writer = None
    for rows in pool.map(run, cases):
      if writer is None:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
      for row in rows:
        writer.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()})
      f.flush()


if __name__ == "__main__":
  main()
