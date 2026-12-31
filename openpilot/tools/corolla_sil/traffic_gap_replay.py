"""Paired six-second US-101 gap trials and derived scores. No use of future positions in feedback."""
import argparse
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import ngsim, traffic, traffic_delay, traffic_probe_launch
from openpilot.tools.corolla_sil import traffic_gap as gap
from openpilot.tools.corolla_sil import traffic_probe as probe
from openpilot.tools.corolla_sil import traffic_probe_replay as replay
from openpilot.tools.corolla_sil.road_eval import write

DT = probe.DT
N = gap.COUNT
SELECTED = (26, 126, 128, 166, 201, 212, 364, 474)
SHORT = {"recorded": "r", "coast": "c", "front": "f", "guard": "g", "lag": "l"}


def truth(data, order, offsets, frame, ego_id):
  rows = order[offsets[frame]:offsets[frame+N+1]]
  rows = rows[data[rows, 0] != ego_id]
  k = data[rows, 1].astype(int)-frame
  next_row = np.minimum(rows+1, len(data)-1)
  paired = (k < N) & (rows < len(data)-1) & (data[next_row, 0] == data[rows, 0])
  vx, vy = ((data[rows+paired, 4:6]-data[rows, 4:6])*traffic.FT/DT).T
  return probe.Tracks(k, data[rows, 0].astype(int), data[rows, 4]*traffic.FT, data[rows, 5]*traffic.FT, vx, vy,
                      data[rows, 9]*traffic.FT, data[rows, 8]*traffic.FT, paired*DT)


def relative(world, y):
  rate = np.r_[np.diff(y)/DT, 0.]
  return replace(world, y=world.y-y[world.frame], vy=world.vy-rate[world.frame])


def face(hit, tracks):
  """First surface of the axis-aligned longitudinal slab. Flag initial and unobserved entries."""
  if hit is None:
    return ""
  if hit.time <= probe.EPS or len(hit.ids) != 1:
    return "unknown"
  t = hit.time-tracks.frame*DT
  candidates = np.flatnonzero((tracks.ids == hit.ids[0]) & (t > probe.EPS) & (t <= tracks.duration+probe.EPS))
  if not len(candidates):
    return "unknown"
  i = candidates[0]
  d = tracks.y[i]+t[i]*tracks.vy[i]
  if abs(d-tracks.length[i]) < 1e-7:
    return "nose"
  if abs(d+traffic.LENGTH) < 1e-7:
    return "tail"
  return "side"


@dataclass(frozen=True)
class Score:
  trial: gap.Trial
  hit: probe.Hit | None
  side: str
  changes: tuple[int, ...]
  cutoff: int
  status: str
  edge: bool
  uncertain: bool

  def text(self):
    if self.hit is None:
      return self.status
    return "|".join(map(str, self.hit.ids))+f"@{self.hit.time+.5:.5f}"+self.side[0]


def score(trial, world, origin, target):
  tracks = relative(world, trial.y)
  hit = probe.overlap(trial.lateral, tracks)
  end = hit.time if hit else N*DT
  before = np.arange(N)*DT < end-probe.EPS
  changes = tuple(j for j in trial.changes if before[j])
  status = "X" if hit else "T" if probe.settled(trial.lateral, target) else "O" if probe.settled(trial.lateral, origin) else "U"
  # Max distance from a parabolic step to its chord is |a|*DT^2/8. Test on the same simulated trace.
  bound = gap.BRAKE*DT**2/8.
  uncertain = False
  if trial.gaps:
    other = probe.overlap(trial.lateral, tracks, 0., -bound if hit else bound)
    uncertain = bool(hit) != bool(other)
  edge = bool(np.any((trial.y < 90.) | (trial.y > 530.)))
  return Score(trial, hit, face(hit, tracks), changes, int(before.sum()), status, edge, uncertain)


def metrics(s, coast):
  trace, stop = s.trial, s.cutoff
  a = trace.acceleration[:stop]
  return Counter(requests=1, contact=int(bool(s.hit)), late=int(bool(s.hit and s.hit.time > 4.+probe.EPS)),
                 nose=int(s.side == "nose"), tail=int(s.side == "tail"), side=int(s.side == "side"),
                 unknown=int(s.side == "unknown"), edge=int(s.edge), edge_hit=int(bool(s.hit) and s.edge),
                 ambiguous=int(s.uncertain), goal_changes=int(bool(s.changes)), resumed=int(len(s.changes) == 2),
                 changed_vs_coast=int(s.changes != coast.changes), brake=int(np.any(a < -.1)), hard=int(np.any(a <= -2.5)),
                 limited=int(trace.constrained[:stop].any()), added=int(bool(s.hit) and not coast.hit),
                 removed=int(not s.hit and bool(coast.hit)), target=int(s.status == "T"), origin=int(s.status == "O"),
                 unfinished=int(s.status == "U"))


def paired(result, before):
  both = result.hit is not None and before.hit is not None
  return Counter(requests=1, reference=int(bool(before.hit)), contact=int(bool(result.hit)),
                 added=int(bool(result.hit) and not before.hit), removed=int(not result.hit and bool(before.hit)),
                 earlier=int(both and result.hit.time < before.hit.time-probe.EPS),
                 changed_actor=int(both and result.hit.ids != before.hit.ids))


def check(variants):
  front, guard = variants["front"], variants["guard"]
  # A change in acceleration can first affect position one integration step *after* its application.
  changes = np.flatnonzero(guard.trial.constrained)
  n = min(N, int(changes[0])+3) if len(changes) else N
  for field in ("y", "speed"):
    if not np.array_equal(getattr(front.trial, field)[:n+1], getattr(guard.trial, field)[:n+1]):
      raise ValueError("Rear constraint leaked into the past")
  for name, lag in (("front", 3), ("guard", 3), ("lag", 8)):
    if not np.array_equal(variants["coast"].trial.y[:lag+1], variants[name].trial.y[:lag+1]):
      raise ValueError("Longitudinal application before reaction delay")


def scenario(data, order, offsets, event, timing):
  start = event.anchor-15
  ego_id, frame = data[start, 0], int(data[start, 1])
  if start+N >= len(data) or data[start+N, 0] != ego_id:
    raise ValueError("Truncated reference")
  obs = tuple(gap.capture(data, order, offsets, frame, ego_id, event.target, gap.sample(j, timing)) for j in range(N))
  history = data[start-12:start+1, 5]*traffic.FT
  x0 = float(data[start, 4]*traffic.FT)
  origin, target = ((lane-.5)*replay.SPACING for lane in (event.lane, event.target))
  return (obs, x0, history, origin, target), data[start:start+N+1, 5]*traffic.FT, truth(data, order, offsets, frame, ego_id)


def trials(args, recording, world, lateral):
  variants = {}
  for name in gap.LONGITUDINAL:
    t = gap.simulate(*args, lateral, name, recorded=recording if name == "recorded" else None)
    variants[name] = score(t, world, args[-2], args[-1])
  check(variants)
  return variants


def verify(totals, reports):
  matched = {}
  for row in replay.read(reports/"traffic_roll_fixed.csv"):
    if row["initial"] != "zero" or row["mode"] != "quiet":
      continue
    for label, key in (("quiet", "contact_65"), (row["reference"], "reference_65")):
      counts = totals[row["kind"], row["timing"], label, "recorded"]
      if counts["contact"] != int(row[key]) or counts["requests"] != int(row["requests"]):
        raise ValueError(f"Changed reference {label}, {row}, {counts}")
      matched[row["kind"], row["timing"], label] = True
  if len(matched) != 18:
    raise ValueError("Missing old references")


def run(data, reports):
  order, offsets = traffic_probe_launch.index(data)
  requests = replay.read(reports/"traffic_probe_launch.csv")
  details = {(int(r["case"]), r["timing"]): r["changes_s"] for r in replay.read(reports/"traffic_roll_cases.csv")
             if r["initial"] == "zero" and r["mode"] == "quiet"}
  totals, controls, examples = {}, {}, []
  for number, (event, row) in enumerate(zip(traffic.events(data), requests, strict=True), 1):
    if row["case"] != str(number) or row["kind"] != event.kind:
      raise ValueError("Wrong original event")
    for timing in traffic_delay.TIMING:
      if row[timing] != "True":
        continue
      args, recorded, world = scenario(data, order, offsets, event, timing)
      grid = {}
      for lateral in gap.LATERAL:
        variants = trials(args, recorded, world, lateral)
        grid[lateral] = variants
        if lateral == "quiet":
          sequence = "|".join(str((j+5)/10.) for j in variants["recorded"].changes)
          if sequence != details.get((number, timing), ""):
            raise ValueError(f"Changed recorded return {number} {timing} {sequence}")
        for name, result in variants.items():
          key = event.kind, timing, lateral, name
          totals.setdefault(key, Counter()).update(metrics(result, variants["coast"]))
        if number in SELECTED or any(v.hit for v in variants.values()):
          examples.append({"case": number, "kind": event.kind[0], "timing": timing[0], "policy": lateral[0],
                           **{SHORT[k]: v.text() for k, v in variants.items()},
                           "edge": "".join(SHORT[k] for k, v in variants.items() if v.edge)})
      for lateral in gap.LATERAL:
        for method, reference in (("guard", "front"), ("lag", "guard"), ("guard", "coast"), ("guard", "recorded")):
          old = grid[lateral][reference]
          s = grid[lateral][method]
          for scope in ("all", "inner") if not s.edge and not old.edge else ("all",):
            key = event.kind, lateral, method, reference, scope
            controls.setdefault(key, Counter()).update(paired(s, old))
      for method in gap.LONGITUDINAL:
        s, old = grid["quiet"][method], grid["commit"][method]
        for scope in ("all", "inner") if not s.edge and not old.edge else ("all",):
          key = event.kind, "quiet", method, "commit", scope
          controls.setdefault(key, Counter()).update(paired(s, old))
    if number % 50 == 0:
      print(number, len(examples), flush=True)
  verify(totals, reports)
  rows = [{"kind": k, "timing": t, "lateral": l, "motion": m, **stats} for (k, t, l, m), stats in sorted(totals.items())]
  pairs = [{"kind": k, "lateral": l, "motion": m, "vs": b, "scope": s, **stats} for (k, l, m, b, s), stats in sorted(controls.items())]
  return rows, pairs, examples


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("path", type=Path)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  rows, pairs, cases = run(ngsim.load(args.path), args.reports)
  write(args.out/"traffic_gap.csv", rows)
  write(args.out/"traffic_gap_pairs.csv", pairs)
  write(args.out/"traffic_gap_cases.csv", cases)


if __name__ == "__main__":
  main()
