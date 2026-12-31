"""Synthetic negative control after denied retries. The leading vehicle may brake after opening a gap."""
import argparse
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import traffic, traffic_probe_launch
from openpilot.tools.corolla_sil import traffic_escape as model
from openpilot.tools.corolla_sil import traffic_gap as gap
from openpilot.tools.corolla_sil import traffic_gap_replay as replay
from openpilot.tools.corolla_sil import traffic_reserve as reserve
from openpilot.tools.corolla_sil.road_eval import write


def position(t, speed, brake):
  """Constant speed until 3.0 s from indicator onset, then decelerate to a standstill."""
  if brake <= 0.:
    return speed*t
  after = np.maximum(0., t-2.5)
  moving = np.minimum(after, speed/brake)
  return speed*(t-after+moving)-.5*brake*moving**2


def convoy(room, brake, timing, *, catching=2.):
  data = np.zeros((4, 111, 18))
  t = (np.arange(111)-15)*.1
  offsets = (0., room+4.5, -gap.LENGTH-16., -gap.LENGTH-7.)
  for i, (v, b) in enumerate(((12., 0.), (15., brake), (12.+catching, 7.), (12., 0.))):
    a = data[i]
    a[:, 0], a[:, 1] = i+1, np.arange(len(t))
    a[:, 13] = 2 if i == 3 else 1
    a[:, 4] = (a[:, 13]-.5)*gap.SPACING/traffic.FT
    a[:, 5] = (200.+offsets[i]+position(t, v, b))/traffic.FT
    a[:, 8:10] = np.array([4.5, 1.8])/traffic.FT
  data = data.reshape(-1, 18)
  event = traffic.Event("steady", 30, 1, 2)
  index = traffic_probe_launch.index(data)
  args, _, world = replay.scenario(data, *index, event, timing)
  if reserve.start(args).plans()["protected"] != "wait" or reserve.drive(args, "wait")[1] is not None:
    raise ValueError("Expected a held request")
  return model.extend(data, index, event, timing, args, world)


def continue_stop(obs, trial):
  """After 9.5 s both neighbors on this lane are stationary. Keep the queue and settle for up to ten seconds."""
  snap = obs[-1]
  same = snap.ids != 4
  if np.any(np.abs(snap.vy[same]) > 1e-9) or np.any(snap.vx):
    raise ValueError("Expected a stopped lead and follower")
  y, v, a = trial.y[-1], trial.speed[-1], trial.acceleration[-2]
  pending = list(trial.demand[-4:-1])
  x = trial.lateral.x[-1]
  i, = np.flatnonzero(snap.ids == 2)
  front = snap.y[i]-snap.length[i]
  for j in range(100):
    neighbors = gap.neighbors(snap, y, v, x, 0., 0.)
    demand, _ = gap.request(neighbors, v, trial.speed[0], True)
    pending.append(demand)
    new, v, a = gap.advance(y, v, a, pending.pop(0))
    if new >= front:
      return f"2@{9.5+(j+(front-y)/(new-y))*.1:.5f}n"
    y = new
  if v > .05:
    raise ValueError("Not yet stationary")
  return "O"


def run():
  for timing in ("fresh", "delay"):
    for brake in (0, 4, 6, 8):
      for room in range(16, 37, 2):
        args, tracks = convoy(room, brake, timing)
        row = {"timing": timing, "lead_brake": brake, "gap_m": room}
        for mode in model.MODES:
          base, exchange = model.solve(args, tracks, mode)
          if exchange.actions:
            raise ValueError("Unexpected reactive vehicle in scripted control")
          s = model.score(tracks, args[-2], base, exchange, model.END)
          k = int(np.floor(10.*s.end+model.probe.EPS))
          row[mode] = s.ego
          row[mode+"_late"] = continue_stop(args[0], base) if brake and not s.contact else s.ego
          row[mode+"_v3"] = base.speed[25]
          row[mode+"_last_v"] = base.speed[k]
          row[mode+"_ambiguous"] = int(s.uncertain)
        yield row


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--csv", type=Path, required=True)
  write(parser.parse_args().csv, list(run()))


if __name__ == "__main__":
  main()
