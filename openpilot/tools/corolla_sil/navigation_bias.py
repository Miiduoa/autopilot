"""Offline sensitivity to lateral offsets between two GPS sources.

One source at a time. Store raw reported coordinates, course and clocks.
A location on the old source is a relative reference only. A change cannot
determine which source is right. No real receiver, route service or car IO.
"""
import argparse
from collections import Counter
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from openpilot.selfdrive.navigation.route import local_meters
from openpilot.tools.corolla_sil import navigation_arrival as arrival
from openpilot.tools.corolla_sil import navigation_revisit as revisit
from openpilot.tools.corolla_sil.navigation_arrival import Observation
from openpilot.tools.corolla_sil.road_eval import write

# Lateral injection in meters left of instantaneous motion, by source.
OFFSETS = {"clean": (0., 0.), "left4": (0., 4.), "right4": (0., -4.), "left8": (0., 8.), "right8": (0., -8.),
           "spike": (0., 0.), "old8": (8., 0.), "both8": (8., 8.)}
COS_TURN = np.cos(np.deg2rad(15.))


def left(bearing: float) -> np.ndarray:
  """Local east/north unit normal for a course clockwise from north."""
  angle = np.deg2rad(bearing)
  return np.array([-np.cos(angle), np.sin(angle)])


def lateral(a: Observation, b: Observation) -> float | None:
  """Shift along A's left axis that puts the displacement parallel to mean course."""
  elapsed = b.time - a.time
  if elapsed <= 0 or not np.isfinite((*a.location, *b.location, a.bearing, b.bearing)).all():
    return None
  axis, end = left(a.bearing), left(b.bearing)
  if axis @ end < COS_TURN:
    return None
  normal = axis + end
  move = local_meters(b.location, a.location)
  forward = np.array([normal[1], -normal[0]]) / np.linalg.norm(normal)
  if forward @ move < 2. * elapsed:
    return None
  return float(normal @ move / (normal @ axis))


class RelativeFix(arrival._Receiver):
  """At a switch, withhold a suspected jump and check it against one further packet."""
  def __init__(self):
    super().__init__()
    self.history: list[Observation] = []
    self.pending: tuple[Observation, float] | None = None
    self.offset: np.ndarray | None = None
    self.detected: float | None = None
    self.confirmed: float | None = None

  def consume(self, obs: Observation):
    if self.history and obs.source != self.history[-1].source:
      self.pending = self.offset = self.detected = self.confirmed = None
      if len(self.history) == 2:
        a, b = self.history
        if (.5 <= b.time - a.time <= 1.5 and b.stamp > a.stamp and .5 <= obs.time - b.time <= 1.5):
          previous = lateral(a, b)
          estimate = lateral(b, obs)
          if previous is not None and abs(previous) <= 1. and estimate is not None and 1. < abs(estimate) <= 12.:
            self.pending = b, estimate
            self.detected = estimate
      self.history.clear()
    elif self.pending is not None:
      anchor, initial = self.pending
      self.pending = None
      last = self.history[-1]
      if .5 <= obs.time - last.time <= 1.5 and obs.stamp > last.stamp:
        second = lateral(anchor, obs)
        if second is not None and 1. < abs(second) <= 12. and abs(second - initial) <= 1.:
          self.confirmed = (initial + second) / 2.
          self.offset = self.confirmed * left(anchor.bearing) / arrival.nav._scale(anchor.location[1])
    self.history = (self.history + [obs])[-2:]
    if self.offset is not None:
      x, y = obs.location - self.offset
      obs = replace(obs, location=(float(x), float(y)))
    super().consume(obs)
    if self.pending is not None:
      # Preserve the update tick but supply no usable fix. Never backfill the withheld packet.
      self.valid[obs.source] = False


def feed(track: np.ndarray, mode: str) -> list[Observation]:
  old, new = OFFSETS[mode]
  result = []
  for obs in arrival.observations(track, "switch"):
    shift = old if obs.time < 3 else new
    if mode == "spike" and obs.time == 3:
      shift = 8.
    x, y = arrival.offset_point(track[10 * obs.time], shift)
    result.append(replace(obs, location=(float(x), float(y))))
  return result


def paired(data: list[Observation], destination: np.ndarray, track: np.ndarray) -> list[dict]:
  """RouteEngine and the earlier Revisit arrival logic are identical across the pair."""
  prior = revisit.run(data, destination, "revisit")
  with patch.object(arrival, "_Receiver", RelativeFix):
    adjusted = revisit.run(data, destination, "revisit")
  return [{**row, **arrival.grade(track, destination, row)} for row in (prior, adjusted)]


def monitor(data: list[Observation]) -> Counter:
  """One count per GPS stream, regardless of how early any destination replay stopped."""
  receiver = RelativeFix()
  for obs in data:
    receiver.consume(obs)
  return Counter(streams=1, suspected=int(receiver.detected is not None), confirmed=int(receiver.confirmed is not None),
                 left=int(receiver.confirmed is not None and receiver.confirmed > 0.),
                 right=int(receiver.confirmed is not None and receiver.confirmed < 0.))


def summary(suite: str, mode: str, pairs: list[list[dict]]) -> list[dict]:
  totals = {"revisit": Counter(), "relative": Counter()}
  for pair in pairs:
    prior = revisit.grade(pair[0])
    for counts, row in zip(totals.values(), pair, strict=True):
      stats = revisit.grade(row)
      for event in ("early_removal", "missed_removal"):
        stats["fixed_" + event] = int(prior[event] and not stats[event])
        stats["new_" + event] = int(stats[event] and not prior[event])
      counts.update(stats)
  return [{"suite": suite, "mode": mode, "arm": name, **counts} for name, counts in totals.items()]


def twins():
  """Both labels use the same 1 Hz coordinates, including the same 8 m step."""
  base = np.zeros((arrival.LENGTH, 3))
  base[:, 0] = 12. * (np.arange(arrival.LENGTH) / 10. - 3.5) / arrival.nav.SCALE
  reports = feed(base, "left8")
  parallel = base.copy()
  parallel[:, 1] = 8. / arrival.nav.SCALE
  return reports, base, parallel


def evaluate(directory: Path) -> tuple[list[dict], list[dict]]:
  paths = arrival.nav.load(directory)
  tracks = [data[t:t + arrival.LENGTH] for data in paths.values()
            for t in (*arrival.starts(len(data)), *revisit.middle_starts(len(data)))]
  scores, signals = [], []
  for mode in OFFSETS:
    counts = Counter()
    results = []
    for track in tracks:
      data = feed(track, mode)
      counts.update(monitor(data))
      for distance in arrival.OFFSETS:
        destination = arrival.offset_point(track[35], distance)
        results.append(paired(data, destination, track))
    signals.append({"mode": mode, **counts})
    scores.extend(summary("recorded", mode, results))
    print(mode, len(results), "pairs", flush=True)

  data, base, parallel = twins()
  for name, truth in (("new_wrong", base), ("old_wrong", parallel)):
    scores.extend(summary("synthetic", name, [paired(data, np.zeros(2), truth)]))
  for name, data, truth in revisit.stresses():
    scores.extend(summary("synthetic", name, [paired(data, np.zeros(2), truth)]))
  return scores, signals


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  scores, signals = evaluate(args.directory)
  args.out.mkdir(parents=True, exist_ok=True)
  write(args.out / "navigation_bias.csv", scores)
  write(args.out / "navigation_bias_signals.csv", signals)


if __name__ == "__main__":
  main()
