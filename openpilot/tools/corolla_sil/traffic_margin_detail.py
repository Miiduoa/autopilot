"""Selected timing explanations. Current packet IDs are used to match history and to audit, never to select a maneuver."""
import argparse
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import ngsim, traffic, traffic_probe_launch
from openpilot.tools.corolla_sil import traffic_escape as prior
from openpilot.tools.corolla_sil import traffic_gap as gap
from openpilot.tools.corolla_sil import traffic_gap_replay as replay
from openpilot.tools.corolla_sil import traffic_margin as model
from openpilot.tools.corolla_sil import traffic_margin_stress as stress
from openpilot.tools.corolla_sil import traffic_probe as probe
from openpilot.tools.corolla_sil.road_eval import write

CASES = ((23, "delay"), (26, "fresh"), (213, "fresh"), (316, "fresh"), (444, "delay"), (470, "fresh"))


def stamp(mask):
  k = np.flatnonzero(mask)
  return None if not len(k) else (5+int(k[0]))/10.


def explain(case, timing, mode, obs, trial, fixed, ego, pairs, end):
  t = trial.trial
  before = np.arange(len(trial.spare))*.1 < end-probe.EPS
  i = np.flatnonzero(trial.reduced & before)
  j = int(i[0]) if len(i) else 10
  if not before[j]:
    raise ValueError("No usable decision")
  g = t.gaps[j]
  lead = model.leader(obs[j], obs[j-1], g, t.y[j])

  def value(x):
    return float(x) if np.isfinite(x) else None

  proposed = prior.cruise("follow", g, t.speed[j], t.speed[0], obs[j].age)
  common = before & (np.arange(len(trial.spare))*.1 < fixed[1]-probe.EPS)
  action = stamp(common & (np.abs(t.acceleration[:-1]-fixed[0].acceleration[:-1]) > 1e-9))
  last = int(np.floor(10.*end+probe.EPS))
  return {"case": case, "timing": timing, "mode": mode, "ego": ego, "pairs": pairs, "first_cap_s": stamp(trial.reduced & before),
          "sample_s": (j+5)/10., "speed": t.speed[j], "front": g.front_id, "front_m": value(g.front),
          "closing": g.closing, "rear": g.rear_id, "rear_m": value(g.rear), "catching": g.catching,
          "slowing": int(lead.slowing), "endpoint_m": value(lead.endpoint), "spare_m": value(trial.spare[j]),
          "proposed": gap.request(g, t.speed[j], proposed, True)[0], "selected": t.demand[j], "vs_fixed_s": action,
          "first_out_s": stamp((t.y < 90.) | (t.y > 530.)), "last_y": t.y[last], "min_v": t.speed[:last+1].min()}


def run(data):
  index, events = traffic_probe_launch.index(data), traffic.events(data)
  for number, timing in CASES:
    event = events[number-1]
    args, _, world = replay.scenario(data, *index, event, timing)
    args, tracks = prior.extend(data, index, event, timing, args, world)
    _, fixed, e = model.solve(args, tracks, "fixed")
    stop = prior.score(tracks, args[-2], fixed.trial, e, prior.END).end
    for mode in ("queue", "watch"):
      old, trial, e = model.solve(args, tracks, mode)
      obs, _ = prior.update(args[0], tracks, e.world)
      score = prior.score(tracks, args[-2], old.trial, e, prior.END)
      yield explain(number, timing, mode, obs, trial, (fixed.trial, stop), score.ego, score.pairs, score.end)
  for room, brake in ((16, 0), (34, 6), (34, 8)):
    scene = stress.Scene(room, brake, 3., 0., 3)
    args = stress.synthetic(scene)
    fixed = model.drive(args, "fixed")
    stop = stress.outcome(fixed, scene)[1]
    for mode in ("queue", "watch"):
      trial = model.drive(args, mode)
      ego, end = stress.outcome(trial, scene)
      yield explain(f"gap{room}_brake{brake}", "delay", mode, args[0], trial, (fixed.trial, stop), ego, "", end)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("path", type=Path)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  write(args.csv, list(run(ngsim.load(args.path))))


if __name__ == "__main__":
  main()
