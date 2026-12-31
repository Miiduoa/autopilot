"""Selected paired US-101 counterexamples. Diagnostics have no input to the trial policy."""
import argparse
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import ngsim, traffic, traffic_probe_launch
from openpilot.tools.corolla_sil import traffic_gap as gap
from openpilot.tools.corolla_sil import traffic_gap_follow as follow
from openpilot.tools.corolla_sil import traffic_gap_replay as replay
from openpilot.tools.corolla_sil.road_eval import write
from openpilot.tools.corolla_sil.traffic_probe_replay import read

CASES = (
  (26, "fresh", "quiet"), (26, "delay", "quiet"), (39, "delay", "quiet"), (95, "fresh", "quiet"),
  (128, "fresh", "quiet"), (166, "delay", "quiet"), (201, "fresh", "quiet"), (212, "burst", "quiet"),
  (214, "fresh", "quiet"), (340, "delay", "stay"), (437, "delay", "quiet"), (474, "delay", "quiet"),
)


def first(mask):
  hits = np.flatnonzero(mask)
  return int(hits[0]) if len(hits) else None


def timestamp(j):
  return (j+5)/10. if j is not None else None


def evidence(s):
  t = s.trial
  n = s.cutoff
  end = s.hit.time if s.hit else 6.
  query = first(t.demand[:n] < -.1)
  applied = first(t.acceleration[:n] < -.1)
  limit = first(t.constrained[:n])
  edge = first((t.y < 90.) | (t.y > 530.))
  impact_speed = float(np.interp(end, np.arange(len(t.speed))*.1, t.speed))
  index = limit if limit is not None else query
  other = t.gaps[index] if index is not None else None
  return {"initial_mps": float(t.speed[0]), "changes_s": "|".join(str(timestamp(j)) for j in s.changes),
          "first_request_s": timestamp(query), "applied_s": timestamp(applied), "limited_s": timestamp(limit),
          "limit_steps": int(t.constrained[:n].sum()), "sample_s": timestamp(index),
          "lead": other.front_id if other else None, "gap_m": other.front if other and other.front_id else None,
          "closing_mps": other.closing if other and other.front_id else None,
          "rear": other.rear_id if other else None, "back_m": other.rear if other and other.rear_id else None,
          "catching_mps": other.catching if other and other.rear_id else None,
          "min_a": float(np.min(t.acceleration[:n], initial=0.)), "end_mps": impact_speed,
          "edge_s": timestamp(edge), "result": s.text()}


def run(data, reports):
  index = traffic_probe_launch.index(data)
  events = traffic.events(data)
  priors = {(int(r["case"]), r["timing"], r["policy"]): r for r in read(reports/"traffic_gap_cases.csv")}
  rows = []
  for number, timing, lateral in CASES:
    old = priors[number, timing[0], lateral[0]]
    args, recorded, world = replay.scenario(data, *index, events[number-1], timing)
    for name, result in replay.trials(args, recorded, world, lateral).items():
      if old[replay.SHORT[name]] != result.text():
        raise ValueError("Mismatch with original outcome")
      if name in ("front", "guard", "lag"):
        rows.append({"case": number, "timing": timing, "lateral": lateral, "motion": name, **evidence(result)})
  return rows


def first_touch(world, lhs, rhs, end):
  """Independent scalar interval check for a single pair of linearly moving neighbors."""
  right = {world.frame[i]: i for i in np.flatnonzero(world.ids == rhs)}
  for a in np.flatnonzero(world.ids == lhs):
    time = world.frame[a]*replay.DT
    b = right.get(world.frame[a])
    if b is None or time > end:
      continue
    lo, hi = 0., min(world.duration[a], world.duration[b], end-time)
    width = .5*(world.width[a]+world.width[b])
    for pos, speed, low, high in ((world.x, world.vx, -width, width), (world.y, world.vy, -world.length[a], world.length[b])):
      d = pos[b]-pos[a]
      v = speed[b]-speed[a]
      if v:
        first, last = sorted(((low-d)/v, (high-d)/v))
        lo, hi = max(lo, first), min(hi, last)
      elif not low <= d <= high:
        break
    else:
      if lo <= hi+1e-10:
        return float(time+lo+.5)
  return None


def transfers(data, reports):
  """Inspect the timing of every new third-party overlap under the guarded policy."""
  index = traffic_probe_launch.index(data)
  events = traffic.events(data)
  rows = []
  for row in read(reports/"traffic_gap_follow_cases.csv"):
    if row["motion"] != "guard" or not row["extra"]:
      continue
    event = events[int(row["case"])-1]
    args, _, world = replay.scenario(data, *index, event, row["timing"])
    trial = gap.simulate(*args, "quiet", "guard")
    initial = replay.score(trial, world, *args[-2:])
    alert = follow.triggers(world, trial)
    moved, _ = follow.shift(world, alert, round(float(row["response_s"])*10.))
    end = float(row["hit_s"])-.5 if row["hit_s"] else 6.
    for pair in row["extra"].split("|"):
      a, b = map(int, pair.split("-"))
      when = first_touch(moved, a, b, end)
      if not when or first_touch(world, a, b, end) is not None or initial.text() != row["reference"]:
        raise ValueError("Pair does not match the primary score")
      rows.append({"case": row["case"], "timing": row["timing"], "response_s": row["response_s"],
                   "edge": initial.edge, "reference": initial.text(), "action": row["action"], "pair": pair, "pair_s": when})
  return rows


def speed_check(data):
  """Post-hoc local speed-phase sweep in case 212, preserving all available observations at launch."""
  event = traffic.events(data)[211]
  args, _, world = replay.scenario(data, *traffic_probe_launch.index(data), event, "burst")
  obs, _, history, origin, target = args
  rows = []
  for n, bias in [(3, 0.), (10, 0.), *((5, j*.005) for j in range(-10, 11))]:
    trial = gap.simulate(*args, "quiet", "guard", speed_history=n, speed_bias=bias)
    s = replay.score(trial, world, origin, target)
    flags = []
    previous = False
    for j in range(1, 20):
      snap = obs[j]
      latest, old = (trial.y[k] if k >= 0 else history[k-1] for k in (snap.capture, snap.old))
      seen, predicted, d, rate = gap.warning(snap, latest, old)
      held = previous or seen or predicted
      previous = seen
      if j+5 >= 16:
        rear, forward = (gap.risk(trial.lateral.x[j], trial.lateral.vx[j], goal, snap, d, rate) for goal in (origin, target))
        flags.append("H" if held else "R" if rear and not forward else "-")
      if j in s.changes[1:]:
        break
    rows.append({"history_s": n/10., "bias_mps": bias, "speed_mps": float(trial.speed[0]),
                 "changes_s": "|".join(str(timestamp(j)) for j in s.changes), "flags": "".join(flags),
                 "limits": int(trial.constrained[:s.cutoff].sum()), "min_a": float(np.min(trial.acceleration[:s.cutoff], initial=0.)),
                 "result": s.text()})
  return rows


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("path", type=Path)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  data = ngsim.load(args.path)
  write(args.csv.with_name("traffic_gap_speed.csv"), speed_check(data))
  write(args.csv, run(data, args.reports))
  write(args.csv.with_name("traffic_gap_transfer.csv"), transfers(data, args.reports))


if __name__ == "__main__":
  main()
