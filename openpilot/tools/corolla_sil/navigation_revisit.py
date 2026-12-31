"""Desktop-only paired replay of discontinuous GPS fixes near a destination.

The new candidate changes only restoration of interpolation after a gap.
Both arms inherit the ordinary route, arrival and departure checks. The
replay fixtures supply offline params, clocks, route responses and messages.
"""
import argparse
from collections import Counter, defaultdict
import csv
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np

from openpilot.selfdrive.navigation.route import local_meters, nearest_segment
from openpilot.tools.corolla_sil import navigation_arrival as arrival
from openpilot.tools.corolla_sil import navigation_gap as gap
from openpilot.tools.corolla_sil.road_eval import write

REFERENCE = Path(__file__).resolve().parents[3] / "docs/altis/research/navigation_arrival.csv"
COS_MAX_TURN = np.cos(np.deg2rad(10.))


def supported(a, b, c, destination, before: float, elapsed: float) -> bool:
  """Two successive chord velocities, timed at the midpoints of their receive intervals."""
  if not .5 <= before <= 1.5 or not .5 <= elapsed <= 2.:
    return False
  p, q, r = local_meters([a, b, c], destination)
  u, v = (q - p) / before, (r - q) / elapsed
  s, t = np.linalg.norm(u), np.linalg.norm(v)
  if min(s, t) < 2. or u @ v < COS_MAX_TURN * s * t or np.linalg.norm(v - u) > 2. * ((before + elapsed) / 2.):
    return False
  # A chord just grazing the usual 5 m circle is weak evidence over missing samples.
  return nearest_segment(q[None], r[None], np.zeros(2))[2] <= 3.


class Revisit(arrival.ConsistencyCheck):
  def observe(self, source: str) -> tuple[bool, bool]:
    # Retain clock and jump rejection and the accepted-fix bookkeeping in
    # send_instruction. Replace just ConsistencyCheck's 1 m extrapolation test.
    ok, continuous = arrival.MotionCheck.observe(self, source)
    if not ok or continuous or not self.sm.updated[source] or len(self.accepted_fixes) < 2:
      return ok, continuous
    (ta, a, route_a), (tb, b, route_b) = self.accepted_fixes
    if (self.route is not None and route_a is route_b is self.route and self.nav_destination is not None
        and self.requested_destination() == self.nav_destination
        and supported(a, b, self.last_position, self.nav_destination, tb - ta, self.sm.recv_time[source] - tb)):
      self.previous_fix = b
      self.joins += 1
      return True, True
    return ok, continuous


ARMS = {"consistent": arrival.ConsistencyCheck, "revisit": Revisit}


def run(data, destination, arm: str) -> dict:
  """Single-worker fixture injection. Neither the reference trajectory nor the fault type enters the engine."""
  with patch.object(arrival, "ConsistencyCheck", ARMS[arm]):
    return arrival.replay(data, destination, "consistent")


def middle_starts(n: int) -> range:
  """Distinct complete windows after the first 71 samples and before the last 71."""
  return range(arrival.LENGTH, n - 2 * arrival.LENGTH + 1, arrival.LENGTH)


def paired(data, destination, track) -> list[dict]:
  results = [run(data, destination, arm) for arm in ARMS]
  return [{**r, **arrival.grade(track, destination, r)} for r in results]


def recorded(directory: Path):
  with REFERENCE.open(newline="") as f:
    previous = iter([r for r in csv.DictReader(f) if r["arm"] == "consistent"])
  for key, track in arrival.nav.load(directory).items():
    for suite, starts in (("previous", arrival.starts(len(track))), ("middle", middle_starts(len(track)))):
      for start in starts:
        segment = track[start:start + arrival.LENGTH]
        for mode, offset in product(arrival.MODES, arrival.OFFSETS):
          data = list(arrival.observations(segment, mode))
          goal = arrival.offset_point(segment[25], offset)
          pair = paired(data, goal, segment)
          if suite == "previous":
            check = {"seq": key, "start": start, "mode": mode, "offset": offset, "arm": "consistent", **pair[0]}
            if {k: "" if v is None else str(v) for k, v in check.items()} != next(previous, None):
              raise ValueError(f"Baseline changed at {key}/{start}/{mode}/{offset}")
          yield suite, mode, pair
  if next(previous, None) is not None:
    raise ValueError("Unreplayed reference cases")


def synthetic():
  """Two hidden paths per message stream. References are sampled at the original fixture poll times."""
  for name in gap.SCENARIOS:
    path, fixes = gap.scenario(name)
    pair = []
    for policy in ARMS.values():
      with patch.object(gap, "ContinuousArrival", policy):
        row = gap.replay(fixes, True)
      pair.append({**row, "visit_s": row["visited_s"]})
    visit = next(f.now for f, x in zip(fixes, path, strict=True) if x >= -5)
    leave = next((f.now for f, x in zip(fixes, path, strict=True) if f.now > visit and x > 25), None)
    for scenario, arrival_ref, departure_ref in (("center", visit, leave), ("parallel", None, None)):
      yield "gap", scenario, [{**r, "arrival_ref_s": arrival_ref, "departure_ref_s": departure_ref} for r in pair]


def stresses():
  """Counterexamples sharing observations despite distinct true paths. Distances in meters."""
  time = np.arange(arrival.LENGTH) / 10.
  base = np.zeros((arrival.LENGTH, 3))
  base[:, 0] = (time - 2.5) * 14. / arrival.nav.SCALE

  def shifted(dy):
    path = base.copy()
    path[:, 1] = dy / arrival.nav.SCALE
    return path

  # On switching receivers, the reported position shifts 1.5 m sideways.
  # The data equally support a smaller bias and an unnoticed parallel road.
  reports = list(arrival.observations(shifted(1.5 * (time >= 3.)), "switch"))
  yield "step_center", reports, base
  yield "step_parallel", reports, shifted(8.)
  # The two 1 Hz endpoints hide 20 cm of lateral movement at 2.5 s.
  edge = shifted(4.9)
  reports = list(arrival.observations(edge, "switch"))
  yield "edge_straight", reports, edge
  yield "edge_bend", reports, shifted(4.9 + .2 * np.sin(np.pi * np.clip(time - 2., 0., 1.)) ** 2)
  # Even a valid chord can end outside the inherited 25 m departure radius.
  fast = base.copy()
  fast[:, 0] = (time - 2.5) * 20. / arrival.nav.SCALE
  yield "past_gate", list(arrival.observations(fast, "skip")), fast


def comparisons(directory: Path):
  yield from recorded(directory)
  yield from synthetic()
  for name, reports, path in stresses():
    yield "stress", name, paired(reports, np.zeros(2), path)


def grade(row: dict) -> Counter:
  """Distinguish never, too soon and late, and keep updates separate from entire journeys."""
  result = Counter(cases=1, updates=row["updates"], invalid=row["invalid"])
  for event, expected, actual in (("visit", row["arrival_ref_s"], row["visit_s"]),
                                  ("removal", row["departure_ref_s"], row["removed_s"])):
    result["expected_" + event] = int(expected is not None)
    result["early_" + event] = int(actual is not None and (expected is None or actual < expected))
    result["missed_" + event] = int(actual is None and expected is not None)
    result["late_" + event] = int(actual is not None and expected is not None and actual > expected)
  return result


def summarize(pairs) -> list[dict]:
  counts = defaultdict(Counter)
  for suite, mode, outcomes in pairs:
    base = grade(outcomes[0])
    for arm, row in zip(ARMS, outcomes, strict=True):
      stats = grade(row)
      for event in ("early_removal", "missed_removal"):
        stats["fixed_" + event] = int(base[event] and not stats[event])
        stats["new_" + event] = int(stats[event] and not base[event])
      counts[suite, mode, arm].update(stats)
  return [{"suite": suite, "mode": mode, "arm": arm, **row} for (suite, mode, arm), row in counts.items()]


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--csv", required=True, type=Path)
  args = parser.parse_args()
  if args.csv.suffix != ".csv" or args.csv.resolve() == REFERENCE.resolve():
    parser.error("Expected a separate CSV output")
  rows = summarize(comparisons(args.directory))
  args.csv.parent.mkdir(parents=True, exist_ok=True)
  write(args.csv, rows)


if __name__ == "__main__":
  main()
