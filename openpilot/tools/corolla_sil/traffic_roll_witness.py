"""Post-hoc single-return grid and 1406 attribution for the US-101 case 212 counterexample."""
import argparse
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import ngsim, traffic, traffic_probe_launch
from openpilot.tools.corolla_sil import traffic_probe as probe
from openpilot.tools.corolla_sil import traffic_probe_replay as replay
from openpilot.tools.corolla_sil import traffic_roll as roll
from openpilot.tools.corolla_sil.road_eval import write


def resume(path, step, goal):
  """Replay the recorded prefix and change the simulated goal exactly once at a chosen sample."""
  if not 0 <= step < probe.STEPS:
    raise ValueError("Outside decision grid")
  future = probe.predict(path.x[step], path.vx[step], goal, probe.STEPS-step)
  return probe.Trace(*(np.r_[a[:step], b] for a, b in ((path.x, future.x), (path.vx, future.vx), (path.ax, future.ax))))


def time(hit, t=.5):
  return None if hit is None else float(t+hit.time)


def ids(hit):
  return None if hit is None else "|".join(map(str, hit.ids))


def investigate(data):
  event = traffic.events(data)[211]
  args = (data, *traffic_probe_launch.index(data), event)
  if (event.lane, event.target) != (3, 2):
    raise ValueError("Changed case")
  origin, target = ((k-.5)*replay.SPACING for k in (event.lane, event.target))
  x0 = float(data[event.anchor-15, 4]*traffic.FT)
  warnings = roll.warnings(*args, "burst")
  risk = roll.predictor(*args, "burst")
  motion = roll.roll(x0, 0., origin, target, "burst", warnings, risk, roll.MODES["baseline"])
  truth, _ = replay.scoring(*args)
  path = motion.path
  crash = probe.overlap(path, truth)
  if motion.changes != (1,) or crash is None or crash.ids != (1406,) or round(crash.time+.5, 5) != 4.02508:
    raise ValueError("Unexpected first contact or initial decision")
  for j in range(motion.changes[0], probe.STEPS):
    if j*probe.DT >= crash.time-probe.EPS:
      break
    tick = j+roll.START
    t = tick/10.
    state = (path.x[j], path.vx[j])
    row = {"time_s": t, "capture_s": roll.clock(tick, "burst").latest/10., "held": warnings[tick],
           "progress": float((state[0]-origin)/(target-origin)), "vx_mps": float(state[1])}
    for n in (20, 40):
      prefix = f"h{n//10}_"
      back, forward = (risk(j, *state, goal, n) for goal in (origin, target))
      # Only the scorer identifies the eventually hit vehicle.
      packet = roll.packet(*args, "burst", j, n)
      who = packet.ids == 1406
      selected = probe.Tracks(*(getattr(packet, k)[who] for k in packet.__dataclass_fields__))
      matched = probe.overlap(probe.predict(*state, origin, n), selected, .25, 1.)
      row.update({prefix+"origin_id": ids(back), prefix+"origin_s": time(back, t),
                  prefix+"target_id": ids(forward), prefix+"target_s": time(forward, t),
                  prefix+"seen_1406": bool(np.any(who)), prefix+"pred_1406_s": time(matched, t)})
    variant = resume(path, j, target)
    actual = replay.assess(variant, truth, origin, target)
    hit = actual.hits["base"]
    row.update(resume_hit_s=time(hit), resume_id=ids(hit), resume_end=actual.finish,
               narrow_hit_s=time(actual.hits["narrow"]), wide_hit_s=time(actual.hits["wide"]))
    yield row


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("path", type=Path)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  write(args.csv, list(investigate(ngsim.load(args.path))))


if __name__ == "__main__":
  main()
